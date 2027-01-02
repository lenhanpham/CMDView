import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest


CI_DIR = Path(__file__).resolve().parent
REPO_ROOT = CI_DIR.parent
RUNNER_PATH = CI_DIR / "run-tests.py"
GROUPS_TOML = CI_DIR / "test-groups.toml"
DEPS_TOML = CI_DIR / "test-dependencies.toml"


def load_runner_module():
    if not RUNNER_PATH.exists():
        raise FileNotFoundError(f"Missing runner script: {RUNNER_PATH}")
    spec = importlib.util.spec_from_file_location("cmdview_run_tests", RUNNER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def discover_rust_test_file_modules(src_root: Path) -> dict[str, set[str]]:
    """Map relative src/*.rs paths with #[test] to their Rust test module prefixes."""
    mod_re = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{", re.MULTILINE)
    test_attr_re = re.compile(r"#\[\s*(?:tokio::)?test\b")
    by_file: dict[str, set[str]] = {}
    for rs_file in sorted(src_root.rglob("*.rs")):
        text = rs_file.read_text(encoding="utf-8")
        if not test_attr_re.search(text):
            continue
        rel_repo = rs_file.relative_to(src_root.parent).as_posix()
        rel = rs_file.relative_to(src_root).with_suffix("")
        parts = list(rel.parts)
        base = "" if parts == ["main"] else "::".join(parts)
        inline_mods = mod_re.findall(text)
        mods: set[str] = set()
        if inline_mods:
            for m_name in inline_mods:
                mods.add(f"{base}::{m_name}::" if base else f"{m_name}::")
        else:
            mods.add(f"{base}::" if base else "")
        by_file[rel_repo] = mods
    return by_file


def discover_rust_test_module_paths(src_root: Path) -> set[str]:
    """Return Rust module paths (e.g. 'chem::basis::tests::') for every file with #[test]."""
    all_mods: set[str] = set()
    for mods in discover_rust_test_file_modules(src_root).values():
        all_mods.update(mods)
    return all_mods


class TestSelectionEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rt = load_runner_module()
        cls.config = cls.rt.load_config(GROUPS_TOML, DEPS_TOML)

    def test_config_loads_and_covers_all_rust_test_modules(self):
        named_prefixes = [
            flt
            for name, grp in self.config.groups.items()
            if name != "all" and not grp.full_suite
            for flt in grp.filters
        ]
        self.assertGreaterEqual(len(self.config.groups), 12)
        rust_test_modules = discover_rust_test_module_paths(REPO_ROOT / "src")
        self.assertGreaterEqual(len(rust_test_modules), 48)
        uncovered = [
            mod
            for mod in sorted(rust_test_modules)
            if not any(mod.startswith(prefix) for prefix in named_prefixes)
        ]
        self.assertEqual(
            uncovered,
            [],
            f"Rust #[test] modules not covered by ci/test-groups.toml: {uncovered}",
        )

        # Every #[test]-bearing .rs file must select its own test module(s) (or full suite) when edited.
        by_file = discover_rust_test_file_modules(REPO_ROOT / "src")
        missing_self_selection: list[str] = []
        for rel_file, mod_paths in sorted(by_file.items()):
            plan = self.rt.select_test_plan(
                self.config,
                self.rt.DiffResult(files=(rel_file,), diff_failed=False, source="audit"),
                requested_level="automatic",
                event_name="push",
            )
            if "all" in plan.selected_groups:
                continue
            selected_prefixes = [
                flt
                for grp_name in plan.selected_groups
                for flt in self.config.groups[grp_name].filters
            ]
            for mod_p in sorted(mod_paths):
                if not any(mod_p.startswith(prefix) for prefix in selected_prefixes):
                    missing_self_selection.append(f"{rel_file} -> {mod_p}")
        self.assertEqual(
            missing_self_selection,
            [],
            f"Test-bearing files whose own #[test] modules are not selected when edited: {missing_self_selection}",
        )

    def test_every_tracked_file_in_repo_is_classified(self):
        proc = subprocess.run(
            ["git", "-c", "core.quotePath=false", "ls-files"],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        untracked_proc = subprocess.run(
            [
                "git",
                "-c",
                "core.quotePath=false",
                "ls-files",
                "--others",
                "--exclude-standard",
            ],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        tracked = [
            line.strip()
            for line in [*proc.stdout.splitlines(), *untracked_proc.stdout.splitlines()]
            if line.strip() and not self.rt.is_transient_bytecode_path(line.strip())
        ]
        # Also include new ci/ and workflow files in the working tree.
        for extra in sorted(CI_DIR.glob("*")):
            if extra.is_file() and extra.name != "__pycache__":
                tracked.append(extra.relative_to(REPO_ROOT).as_posix())

        unclassified: list[str] = []
        for rel_path in sorted(set(tracked)):
            in_full = any(self.rt.match_glob(rel_path, p) for p in self.config.always_full)
            in_ign = any(self.rt.match_glob(rel_path, p) for p in self.config.ignore)
            in_paths = any(
                self.rt.match_glob(rel_path, pat) for pat, _ in self.config.path_rules
            )
            if not (in_full or in_ign or in_paths):
                unclassified.append(rel_path)

        self.assertEqual(
            unclassified,
            [],
            f"Tracked repo files missing classification in ci/test-dependencies.toml: {unclassified}",
        )

    def test_glob_matching_handles_double_star_single_star_and_backslashes(self):
        m = self.rt.match_glob
        self.assertTrue(m("src/gpu/compute/shaders/esp.wgsl", "src/gpu/**"))
        self.assertFalse(m("src/gpu.rs", "src/gpu/**"))
        self.assertTrue(m("src/chem/esp.rs", "src/chem/*.rs"))
        self.assertFalse(m("src/chem/sub/esp.rs", "src/chem/*.rs"))
        self.assertTrue(m("README.md", "**/*.md"))
        self.assertTrue(m("docs/GPU_AND_RENDERING.md", "**/*.md"))
        self.assertTrue(m("LICENSE", "LICENSE*"))
        self.assertTrue(m(r"src\io\export\vector\svg.rs", "src/io/export/vector/**"))

    def test_layer1_selective_push_and_transitive_dependencies(self):
        diff_xyz = self.rt.DiffResult(
            files=("src/io/formats/xyz.rs",), diff_failed=False, source="test"
        )
        plan_xyz = self.rt.select_test_plan(
            self.config, diff_xyz, requested_level="automatic", event_name="push"
        )
        self.assertEqual(plan_xyz.effective_level, "selective")
        self.assertFalse(plan_xyz.should_skip)
        self.assertFalse(plan_xyz.build_release)
        self.assertEqual(plan_xyz.os_matrix, ("ubuntu-latest",))
        self.assertIn("io_formats", plan_xyz.selected_groups)
        self.assertIn("surface", plan_xyz.selected_groups)
        self.assertIn("rendering", plan_xyz.selected_groups)  # transitive via surface
        self.assertNotIn("gpu_compute_parity", plan_xyz.selected_groups)

        diff_esp = self.rt.DiffResult(
            files=("src/chem/esp.rs",), diff_failed=False, source="test"
        )
        plan_esp = self.rt.select_test_plan(
            self.config, diff_esp, requested_level="automatic", event_name="push"
        )
        self.assertEqual(plan_esp.effective_level, "selective")
        for expected in (
            "chem_core",
            "esp_core",
            "gpu_compute_unit",
            "gpu_compute_parity",
            "gpu_fallback",
            "surface",
            "rendering",
        ):
            self.assertIn(expected, plan_esp.selected_groups)

    def test_layer2_pr_adds_cross_module_integration_groups(self):
        diff_dcd = self.rt.DiffResult(
            files=("src/io/dcd.rs",), diff_failed=False, source="test"
        )
        plan_pr = self.rt.select_test_plan(
            self.config, diff_dcd, requested_level="automatic", event_name="pull_request"
        )
        self.assertEqual(plan_pr.effective_level, "pr")
        self.assertEqual(plan_pr.os_matrix, ("ubuntu-latest",))
        self.assertFalse(plan_pr.build_release)
        for expected in (
            "spectra_traj",
            "io_formats",
            "gpu_fallback",
            "ui_interaction",
            "rendering",
        ):
            self.assertIn(expected, plan_pr.selected_groups)

    def test_layer3_always_full_and_safe_fallbacks(self):
        for critical_path in (
            "src/chem/basis.rs",
            "src/gpu/compute/shaders/esp.wgsl",
            "src/render/gpu/shaders/post.wgsl",
            "Cargo.toml",
            "Cargo.lock",
            "build/build.rs",
            ".github/workflows/buildandtest.yml",
            "ci/run-tests.py",
        ):
            with self.subTest(path=critical_path):
                diff = self.rt.DiffResult(
                    files=(critical_path,), diff_failed=False, source="test"
                )
                plan = self.rt.select_test_plan(
                    self.config, diff, requested_level="automatic", event_name="push"
                )
                self.assertEqual(plan.effective_level, "full")
                self.assertEqual(plan.selected_groups, ("all",))
                self.assertEqual(
                    plan.os_matrix,
                    ("ubuntu-latest", "windows-latest", "macos-latest"),
                )
                self.assertTrue(plan.build_release)
                self.assertFalse(plan.should_skip)

        # Unmapped future source path -> safe fallback to full
        unmapped_diff = self.rt.DiffResult(
            files=("src/future_subsystem/quantum_md.rs",),
            diff_failed=False,
            source="test",
        )
        unmapped_plan = self.rt.select_test_plan(
            self.config, unmapped_diff, requested_level="automatic", event_name="push"
        )
        self.assertEqual(unmapped_plan.effective_level, "full")
        self.assertEqual(
            unmapped_plan.unmapped_files, ("src/future_subsystem/quantum_md.rs",)
        )

        # Git diff error -> safe fallback to full
        failed_diff = self.rt.DiffResult(files=(), diff_failed=True, source="git-error")
        failed_plan = self.rt.select_test_plan(
            self.config, failed_diff, requested_level="automatic", event_name="push"
        )
        self.assertEqual(failed_plan.effective_level, "full")

        # Docs-only change skips in automatic mode, but runs full on manual full request
        docs_diff = self.rt.DiffResult(
            files=("README.md", "CI-test-strategy.md"), diff_failed=False, source="test"
        )
        docs_auto = self.rt.select_test_plan(
            self.config, docs_diff, requested_level="automatic", event_name="push"
        )
        self.assertEqual(docs_auto.effective_level, "skip")
        self.assertTrue(docs_auto.should_skip)

        docs_manual = self.rt.select_test_plan(
            self.config,
            docs_diff,
            requested_level="full",
            event_name="workflow_dispatch",
            os_override="windows-latest",
        )
        self.assertEqual(docs_manual.effective_level, "full")
        self.assertFalse(docs_manual.should_skip)
        self.assertEqual(docs_manual.os_matrix, ("windows-latest",))

    def test_single_invocation_command_generation_nextest_and_cargo(self):
        diff = self.rt.DiffResult(
            files=("src/gpu/compute/esp_codegen.rs", "src/io/dcd.rs"),
            diff_failed=False,
            source="test",
        )
        plan = self.rt.select_test_plan(
            self.config, diff, requested_level="selective", event_name="push"
        )

        nextest_cmds = self.rt.build_backend_commands(
            self.config, plan, backend="all", runner="nextest"
        )
        self.assertEqual([c.backend for c in nextest_cmds], ["gpu", "cpu"])
        gpu_cmd, cpu_cmd = nextest_cmds
        self.assertEqual(gpu_cmd.env_overrides.get("CMDVIEW_ALLOW_SOFTWARE_GPU"), "1")
        self.assertIn("nextest", gpu_cmd.argv)
        self.assertIn("-E", gpu_cmd.argv)
        gpu_expr = gpu_cmd.argv[gpu_cmd.argv.index("-E") + 1]
        self.assertIn("test(/^gpu::/)", gpu_expr)
        self.assertIn("test(/^app::tests::compute_parity_tests::/)", gpu_expr)
        self.assertIn("test(/^io::dcd::/)", gpu_expr)

        self.assertIn("--no-default-features", cpu_cmd.argv)
        cpu_expr = cpu_cmd.argv[cpu_cmd.argv.index("-E") + 1]
        # GPU-only groups must never be passed to `--no-default-features` CPU runs
        self.assertNotIn("test(/^gpu::/)", cpu_expr)
        self.assertNotIn("compute_parity_tests", cpu_expr)
        self.assertIn("test(/^io::dcd::/)", cpu_expr)

        cargo_cmds = self.rt.build_backend_commands(
            self.config, plan, backend="all", runner="cargo"
        )
        self.assertEqual([c.backend for c in cargo_cmds], ["gpu", "cpu"])
        self.assertEqual(cargo_cmds[0].argv[:2], ("cargo", "test"))
        self.assertIn("--", cargo_cmds[0].argv)
        self.assertIn("--no-default-features", cargo_cmds[1].argv)

    def test_git_diff_handles_all_zero_before_sha_and_deleted_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
            subprocess.run(
                ["git", "config", "user.email", "ci@example.com"], cwd=repo, check=True
            )
            subprocess.run(
                ["git", "config", "user.name", "CI Test"], cwd=repo, check=True
            )
            (repo / "src").mkdir()
            (repo / "src" / "keep.rs").write_text("fn a() {}\n", encoding="utf-8")
            (repo / "src" / "remove_me.rs").write_text("fn b() {}\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)
            sha1 = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=repo,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()

            (repo / "src" / "remove_me.rs").unlink()
            (repo / "src" / "keep.rs").write_text("fn a() { let _x = 1; }\n", encoding="utf-8")
            subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "second"], cwd=repo, check=True)
            sha2 = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=repo,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()

            res_push = self.rt.detect_changed_files(
                repo,
                {
                    "EVENT_NAME": "push",
                    "BEFORE_SHA": sha1,
                    "AFTER_SHA": sha2,
                },
            )
            self.assertFalse(res_push.diff_failed)
            self.assertEqual(set(res_push.files), {"src/keep.rs", "src/remove_me.rs"})

            res_zero = self.rt.detect_changed_files(
                repo,
                {
                    "EVENT_NAME": "push",
                    "BEFORE_SHA": "0" * 40,
                    "AFTER_SHA": sha2,
                },
            )
            self.assertFalse(res_zero.diff_failed)
            self.assertEqual(set(res_zero.files), {"src/keep.rs", "src/remove_me.rs"})

    def test_parse_unified_zero_changed_lines_extracts_exact_added_and_modified_ranges(
        self,
    ):
        sample_diff = "\n".join(
            [
                "diff --git a/src/chem/esp.rs b/src/chem/esp.rs",
                "index 1111111..2222222 100644",
                "--- a/src/chem/esp.rs",
                "+++ b/src/chem/esp.rs",
                "@@ -10,2 +10,0 @@ fn deleted_only() {}",
                "@@ -42 +42 @@ fn single_line() {}",
                "@@ -50,1 +52,1 @@ fn single_with_count() {}",
                "@@ -99,0 +100,3 @@ fn multi_line() {}",
                "diff --git a/src/old.rs b/src/old.rs",
                "deleted file mode 100644",
                "--- a/src/old.rs",
                "+++ /dev/null",
                "@@ -1,5 +0,0 @@",
            ]
        )
        parsed = self.rt.parse_unified_zero_changed_lines(sample_diff)
        self.assertEqual(parsed, {"src/chem/esp.rs": {42, 52, 100, 101, 102}})

    def test_diff_fmt_passes_untouched_legacy_lines_and_fails_badly_formatted_touched_lines(
        self,
    ):
        source_clean_hunk = (
            "use crate::{b, a};\n"
            "\n"
            "fn untouched() {  let _y=2; }\n"
            "\n"
            "fn touched_clean() {\n"
            "    let _x = 1;\n"
            "}\n"
        )
        formatted = (
            "use crate::{a, b};\n"
            "\n"
            "fn untouched() {\n"
            "    let _y = 2;\n"
            "}\n"
            "\n"
            "fn touched_clean() {\n"
            "    let _x = 1;\n"
            "}\n"
        )
        bad_lines = self.rt.find_unformatted_changed_lines(
            source_clean_hunk, formatted, {5, 6, 7}
        )
        self.assertEqual(bad_lines, [])

        bad_untouched_checked = self.rt.find_unformatted_changed_lines(
            source_clean_hunk, formatted, {3}
        )
        self.assertEqual(bad_untouched_checked, [3])

    def test_clippy_json_filter_catches_warnings_on_changed_lines_and_ignores_untouched_lines(
        self,
    ):
        def make_msg(file_name: str, line_start: int, line_end: int, rendered: str, level: str = "warning") -> str:
            return json.dumps(
                {
                    "reason": "compiler-message",
                    "message": {
                        "level": level,
                        "rendered": rendered,
                        "spans": [
                            {
                                "file_name": file_name,
                                "line_start": line_start,
                                "line_end": line_end,
                                "is_primary": True,
                            }
                        ],
                    },
                }
            )

        stream = [
            json.dumps({"reason": "compiler-artifact", "target": {"name": "CMDView"}}),
            make_msg("src/chem/esp.rs", 2352, 2352, "warning: legacy line 2352"),
            make_msg("src/chem/esp.rs", 2399, 2402, "warning: touched span 2399..2402"),
            make_msg(r"src\new_mod.rs", 12, 12, "warning: new untracked file"),
            make_msg("src/new_mod.rs", 1, 1, "note: ignored note", level="note"),
        ]
        changed_map = {
            "src/chem/esp.rs": {2400, 2401},
            "src/new_mod.rs": None,
        }
        hits = self.rt.filter_clippy_json_stream(stream, changed_map)
        self.assertEqual(
            hits,
            [
                "warning: touched span 2399..2402",
                "warning: new untracked file",
            ],
        )

    def test_buildandtest_workflow_preserves_required_status_check_and_wires_outputs(
        self,
    ):
        wf = (REPO_ROOT / ".github" / "workflows" / "buildandtest.yml").read_text(
            encoding="utf-8"
        )
        self.assertEqual(wf.count("${{"), wf.count("}}"))
        self.assertNotIn(r"\'", wf)
        for required_snippet in (
            "- main",
            "- dev",
            "test_level:",
            "fetch-depth: 0",
            'python3 -m unittest discover -s ci -p "test_*.py"',
            "python3 ci/run-tests.py --plan-only --github-output",
            "bash ci/validate.sh",
            "fromJson(needs.validate.outputs.os_matrix)",
            "--backend gpu",
            "--backend cpu",
            "CMDVIEW_ALLOW_SOFTWARE_GPU",
            "needs.validate.outputs.build_release == 'true'",
            "build-and-test:",
            "name: build-and-test",
            "needs.validate.outputs.should_skip != 'true'",
            '[ "${SHOULD_SKIP}" = "true" ]',
        ):
            self.assertIn(required_snippet, wf)

    def test_release_workflow_gates_all_five_release_targets_on_full_validation(self):
        wf = (REPO_ROOT / ".github" / "workflows" / "release.yml").read_text(
            encoding="utf-8"
        )
        self.assertEqual(wf.count("${{"), wf.count("}}"))
        self.assertNotIn(r"\'", wf)
        for required_snippet in (
            "validate-release:",
            "needs: validate-release",
            "bash ci/validate.sh",
            "python3 ci/run-tests.py --level full --backend all",
            "x86_64-pc-windows-msvc",
            "x86_64-unknown-linux-gnu",
            "aarch64-unknown-linux-gnu",
            "x86_64-apple-darwin",
            "aarch64-apple-darwin",
            "publish-release:",
            "softprops/action-gh-release@v2",
        ):
            self.assertIn(required_snippet, wf)

    def test_github_output_serialization_matches_workflow_consumers(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            def run_plan(file_arg: str) -> dict[str, str]:
                out_file = tmp_dir / f"out_{Path(file_arg).name}.txt"
                rc = self.rt.main(
                    [
                        "--plan-only",
                        "--files",
                        file_arg,
                        "--github-output",
                        str(out_file),
                    ]
                )
                self.assertEqual(rc, 0)
                kv: dict[str, str] = {}
                for line in out_file.read_text(encoding="utf-8").splitlines():
                    k, v = line.split("=", 1)
                    kv[k] = v
                return kv

            sel = run_plan("src/chem/esp.rs")
            self.assertEqual(sel["effective_level"], "selective")
            self.assertEqual(sel["should_skip"], "false")
            self.assertEqual(sel["build_release"], "false")
            self.assertEqual(json.loads(sel["os_matrix"]), ["ubuntu-latest"])
            self.assertEqual(
                self.rt.main(
                    [
                        "--dry-run",
                        "--groups",
                        sel["selected_groups"],
                        "--backend",
                        "gpu",
                    ]
                ),
                0,
            )
            self.assertEqual(
                self.rt.main(
                    [
                        "--dry-run",
                        "--groups",
                        sel["selected_groups"],
                        "--backend",
                        "cpu",
                    ]
                ),
                0,
            )

            full = run_plan("Cargo.toml")
            self.assertEqual(full["effective_level"], "full")
            self.assertEqual(full["build_release"], "true")
            self.assertEqual(
                json.loads(full["os_matrix"]),
                ["ubuntu-latest", "windows-latest", "macos-latest"],
            )
            self.assertEqual(full["selected_groups"], "all")

            skip = run_plan("README.md")
            self.assertEqual(skip["effective_level"], "skip")
            self.assertEqual(skip["should_skip"], "true")
            self.assertEqual(json.loads(skip["os_matrix"]), [])

    def test_pycache_bytecode_and_workflow_dispatch_do_not_force_full_suite(self):
        diff_pyc_only = self.rt.DiffResult(
            files=("ci/__pycache__/run-tests.cpython-312.pyc",),
            diff_failed=False,
            source="test",
        )
        plan_pyc = self.rt.select_test_plan(
            self.config, diff_pyc_only, requested_level="automatic", event_name="push"
        )
        self.assertEqual(plan_pyc.effective_level, "skip")
        self.assertTrue(plan_pyc.should_skip)

        diff_pyc_plus_dcd = self.rt.DiffResult(
            files=("ci/__pycache__/run-tests.cpython-312.pyc", "src/io/dcd.rs"),
            diff_failed=False,
            source="test",
        )
        plan_sel = self.rt.select_test_plan(
            self.config,
            diff_pyc_plus_dcd,
            requested_level="automatic",
            event_name="push",
        )
        self.assertEqual(plan_sel.effective_level, "selective")

        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
            subprocess.run(
                ["git", "config", "user.email", "ci@example.com"], cwd=repo, check=True
            )
            subprocess.run(
                ["git", "config", "user.name", "CI Test"], cwd=repo, check=True
            )
            (repo / "src" / "io").mkdir(parents=True)
            (repo / "src" / "io" / "dcd.rs").write_text("fn a() {}\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "c1"], cwd=repo, check=True)

            (repo / "src" / "io" / "dcd.rs").write_text(
                "fn a() {\n    let _v = 1;\n}\n", encoding="utf-8"
            )
            subprocess.run(["git", "add", "."], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "c2"], cwd=repo, check=True)

            # Simulate unittest creating untracked bytecode prior to workflow_dispatch planning
            (repo / "ci" / "__pycache__").mkdir(parents=True)
            (repo / "ci" / "__pycache__" / "test.cpython-312.pyc").write_bytes(b"\x00")

            wd_diff = self.rt.detect_changed_files(
                repo, {"EVENT_NAME": "workflow_dispatch"}
            )
            self.assertFalse(wd_diff.diff_failed)
            self.assertEqual(wd_diff.files, ("src/io/dcd.rs",))

    def test_git_rename_and_non_ascii_paths_preserve_both_old_and_new_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
            subprocess.run(
                ["git", "config", "user.email", "ci@example.com"], cwd=repo, check=True
            )
            subprocess.run(
                ["git", "config", "user.name", "CI Test"], cwd=repo, check=True
            )
            (repo / "src" / "chem").mkdir(parents=True)
            (repo / "src" / "io").mkdir(parents=True)
            (repo / "docs").mkdir(parents=True)
            body = "pub fn basis_fn() -> i32 {\n    42\n}\n// padding line for rename similarity\n"
            (repo / "src" / "chem" / "basis.rs").write_text(body, encoding="utf-8")
            (repo / "src" / "io" / "café.rs").write_text("fn ok() {}\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "c1"], cwd=repo, check=True)
            sha1 = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=repo,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()

            subprocess.run(
                ["git", "mv", "src/chem/basis.rs", "docs/archived_basis.txt"],
                cwd=repo,
                check=True,
            )
            (repo / "src" / "io" / "café.rs").write_text(
                "fn ok() {\n    let _x = 1;\n}\n", encoding="utf-8"
            )
            subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "c2"], cwd=repo, check=True)
            sha2 = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=repo,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()

            diff = self.rt.detect_changed_files(
                repo,
                {"EVENT_NAME": "push", "BEFORE_SHA": sha1, "AFTER_SHA": sha2},
            )
            self.assertIn("src/chem/basis.rs", diff.files)
            self.assertIn("docs/archived_basis.txt", diff.files)
            self.assertIn("src/io/café.rs", diff.files)

            plan = self.rt.select_test_plan(
                self.config, diff, requested_level="automatic", event_name="push"
            )
            self.assertEqual(plan.effective_level, "full")

    def test_rust_line_detection_dirty_non_rs_force_push_file_fmt_isolation_and_new_file_strictness(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
            subprocess.run(
                ["git", "config", "user.email", "ci@example.com"], cwd=repo, check=True
            )
            subprocess.run(
                ["git", "config", "user.name", "CI Test"], cwd=repo, check=True
            )
            (repo / "src" / "parent").mkdir(parents=True)
            (repo / "Cargo.toml").write_text('[package]\nname = "t"\n', encoding="utf-8")
            (repo / "src" / "prev_commit.rs").write_text("fn p() {}\n", encoding="utf-8")
            # Unformatted child module on disk
            (repo / "src" / "parent" / "child.rs").write_text(
                "pub fn c(){let _z=1;}\n", encoding="utf-8"
            )
            (repo / "src" / "parent.rs").write_text("pub mod child;\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "c1"], cwd=repo, check=True)

            # Commit 2 modifies prev_commit.rs with unformatted code
            (repo / "src" / "prev_commit.rs").write_text(
                "fn p(){let _y=2;}\n", encoding="utf-8"
            )
            subprocess.run(["git", "add", "."], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "c2"], cwd=repo, check=True)
            head_sha = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=repo,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()

            # 1) Dirty non-.rs working tree must NOT fall back to HEAD~1..HEAD
            (repo / "Cargo.toml").write_text(
                '[package]\nname = "t"\nversion = "0.2.0"\n', encoding="utf-8"
            )
            self.assertEqual(self.rt.detect_changed_rust_lines(repo, {}), {})

            # 2) Force-push with unreachable BEFORE_SHA falls back to HEAD~1..HEAD
            unreachable_sha = "deadbeef" * 5
            fp_files = self.rt.detect_changed_files(
                repo,
                {
                    "EVENT_NAME": "push",
                    "BEFORE_SHA": unreachable_sha,
                    "AFTER_SHA": head_sha,
                },
            )
            self.assertFalse(fp_files.diff_failed)
            self.assertIn("src/prev_commit.rs", fp_files.files)
            fp_lines = self.rt.detect_changed_rust_lines(
                repo,
                {
                    "EVENT_NAME": "push",
                    "BEFORE_SHA": unreachable_sha,
                    "AFTER_SHA": head_sha,
                },
            )
            self.assertIn("src/prev_commit.rs", fp_lines)

            # 3) FMT_SCOPE=file on well-formatted parent.rs must NOT chase unformatted child.rs
            (repo / "src" / "parent.rs").write_text(
                "pub mod child;\n\npub fn clean() {\n    let _a = 1;\n}\n",
                encoding="utf-8",
            )
            rc_parent = self.rt.run_fmt_check(
                repo, {"FMT_SCOPE": "file", "FMT_ENFORCE": "1"}
            )
            self.assertEqual(rc_parent, 0)

            # 4) Brand-new untracked unformatted .rs file fails even when FMT_ENFORCE=0
            (repo / "src" / "brand_new.rs").write_text(
                "pub fn bad(){let _x=1;}\n", encoding="utf-8"
            )
            rc_new_bad = self.rt.run_fmt_check(
                repo, {"FMT_SCOPE": "diff", "FMT_ENFORCE": "0"}
            )
            self.assertEqual(rc_new_bad, 1)

    def test_glob_consecutive_and_mid_segment_double_star_preserve_directory_boundaries(
        self,
    ):
        m = self.rt.match_glob
        self.assertTrue(m("src/a/b/foo.rs", "src/**/**/foo.rs"))
        self.assertFalse(m("src/bar_foo.rs", "src/**/**/foo.rs"))
        self.assertTrue(m("foo_dir/bar.rs", "foo**/bar.rs"))
        self.assertFalse(m("foobar.rs", "foo**/bar.rs"))

    def test_pull_request_has_no_paths_ignore_so_required_status_check_always_reports(
        self,
    ):
        wf = (REPO_ROOT / ".github" / "workflows" / "buildandtest.yml").read_text(
            encoding="utf-8"
        )
        pr_match = re.search(
            r"^  pull_request:\n(.*?)(?=^  [a-zA-Z0-9_-]+:|\Z)",
            wf,
            re.MULTILINE | re.DOTALL,
        )
        self.assertIsNotNone(pr_match, "Missing pull_request trigger block")
        assert pr_match is not None
        self.assertNotIn(
            "paths-ignore:",
            pr_match.group(1),
            "pull_request must not use paths-ignore so required build-and-test status check always reports",
        )

        res_only_plan = self.rt.select_test_plan(
            self.config,
            self.rt.DiffResult(
                files=("resources/CMDView-window.png",),
                diff_failed=False,
                source="test",
            ),
            requested_level="automatic",
            event_name="pull_request",
        )
        self.assertEqual(res_only_plan.effective_level, "skip")
        self.assertTrue(res_only_plan.should_skip)

    def test_push_after_failed_run_includes_all_commits_since_last_green_push(self):
        wf = (REPO_ROOT / ".github" / "workflows" / "buildandtest.yml").read_text(
            encoding="utf-8"
        )
        self.assertIn("actions: read", wf)
        self.assertIn("GITHUB_TOKEN:", wf)
        self.assertIn("GITHUB_REPOSITORY:", wf)
        self.assertIn("GITHUB_REF_NAME:", wf)
        self.assertIn("GITHUB_RUN_ID:", wf)

        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
            subprocess.run(
                ["git", "config", "user.email", "ci@example.com"], cwd=repo, check=True
            )
            subprocess.run(
                ["git", "config", "user.name", "CI Test"], cwd=repo, check=True
            )
            (repo / "src" / "chem").mkdir(parents=True)
            (repo / "src" / "io").mkdir(parents=True)
            (repo / "src" / "chem" / "boys.rs").write_text("fn b() {}\n", encoding="utf-8")
            (repo / "src" / "io" / "dcd.rs").write_text("fn d() {}\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "c0-green"], cwd=repo, check=True)
            sha0 = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=repo,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()

            # Commit 1 modifies src/chem/boys.rs and its CI push FAILS
            (repo / "src" / "chem" / "boys.rs").write_text(
                "fn b() {\n    let _broken = 1;\n}\n", encoding="utf-8"
            )
            subprocess.run(["git", "add", "."], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "c1-failed"], cwd=repo, check=True)
            sha1 = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=repo,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()

            # Commit 2 modifies only src/io/dcd.rs
            (repo / "src" / "io" / "dcd.rs").write_text(
                "fn d() {\n    let _next = 2;\n}\n", encoding="utf-8"
            )
            subprocess.run(["git", "add", "."], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "c2-followup"], cwd=repo, check=True)
            sha2 = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=repo,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()

            def fake_runs_with_prior_green(_env):
                return [
                    {"id": 102, "head_sha": sha2, "conclusion": None},
                    {"id": 101, "head_sha": sha1, "conclusion": "failure"},
                    {"id": 100, "head_sha": sha0, "conclusion": "success"},
                ]

            push_env = {
                "GITHUB_ACTIONS": "true",
                "EVENT_NAME": "push",
                "BEFORE_SHA": sha1,
                "AFTER_SHA": sha2,
                "GITHUB_RUN_ID": "102",
                "GITHUB_REPOSITORY": "example/CMDView",
                "GITHUB_REF_NAME": "dev",
                "GITHUB_TOKEN": "test-token",
            }
            diff = self.rt.detect_changed_files(
                repo, push_env, workflow_runs_fetcher=fake_runs_with_prior_green
            )
            self.assertFalse(diff.diff_failed)
            self.assertIn("src/chem/boys.rs", diff.files)
            self.assertIn("src/io/dcd.rs", diff.files)

            plan = self.rt.select_test_plan(
                self.config, diff, requested_level="automatic", event_name="push"
            )
            self.assertIn("chem_core", plan.selected_groups)
            self.assertIn("spectra_traj", plan.selected_groups)

            # Also verify detect_changed_rust_lines includes src/chem/boys.rs since sha0
            rs_lines = self.rt.detect_changed_rust_lines(
                repo, push_env, workflow_runs_fetcher=fake_runs_with_prior_green
            )
            self.assertIn("src/chem/boys.rs", rs_lines)
            self.assertIn("src/io/dcd.rs", rs_lines)

            # If a prior push failed and there has NEVER been a green run on this branch -> full fallback
            def fake_runs_never_green(_env):
                return [
                    {"id": 101, "head_sha": sha1, "conclusion": "failure"},
                ]

            diff_no_green = self.rt.detect_changed_files(
                repo, push_env, workflow_runs_fetcher=fake_runs_never_green
            )
            self.assertTrue(diff_no_green.diff_failed)
            plan_no_green = self.rt.select_test_plan(
                self.config,
                diff_no_green,
                requested_level="automatic",
                event_name="push",
            )
            self.assertEqual(plan_no_green.effective_level, "full")

            # If the GitHub API query raises an error in CI -> safe fallback to full
            def fake_runs_api_error(_env):
                raise OSError("simulated GitHub API 503")

            diff_api_err = self.rt.detect_changed_files(
                repo, push_env, workflow_runs_fetcher=fake_runs_api_error
            )
            self.assertTrue(diff_api_err.diff_failed)
            plan_api_err = self.rt.select_test_plan(
                self.config,
                diff_api_err,
                requested_level="automatic",
                event_name="push",
            )
            self.assertEqual(plan_api_err.effective_level, "full")

    def test_gpu_esp_feeders_select_esp_core_hybrid_integration_tests(self):
        for path in (
            "src/gpu/compute/esp.rs",
            "src/gpu/compute/esp_buffers.rs",
            "src/gpu/compute/esp_codegen.rs",
        ):
            for event in ("push", "pull_request"):
                with self.subTest(path=path, event=event):
                    plan = self.rt.select_test_plan(
                        self.config,
                        self.rt.DiffResult(files=(path,), diff_failed=False, source="test"),
                        requested_level="automatic",
                        event_name=event,
                    )
                    self.assertIn("esp_core", plan.selected_groups)
                    cmds = self.rt.build_backend_commands(
                        self.config, plan, backend="gpu", runner="cargo"
                    )
                    self.assertEqual(len(cmds), 1)
                    self.assertIn("app::hybrid_esp::", cmds[0].argv)

    def test_compute_orchestration_paths_select_gpu_compute_parity(self):
        for path in (
            "src/app/fields.rs",
            "src/app/events.rs",
            "src/app/windows.rs",
            "src/app/settings.rs",
            "src/app.rs",
        ):
            for event in ("push", "pull_request"):
                with self.subTest(path=path, event=event):
                    plan = self.rt.select_test_plan(
                        self.config,
                        self.rt.DiffResult(files=(path,), diff_failed=False, source="test"),
                        requested_level="automatic",
                        event_name=event,
                    )
                    self.assertIn("gpu_compute_parity", plan.selected_groups)
                    cmds = self.rt.build_backend_commands(
                        self.config, plan, backend="gpu", runner="cargo"
                    )
                    self.assertEqual(len(cmds), 1)
                    self.assertIn("app::tests::compute_parity_tests::", cmds[0].argv)

    def test_validate_sh_handles_unset_and_quoted_space_cargo_extra_args_without_globbing(
        self,
    ):
        validate_text = (CI_DIR / "validate.sh").read_text(encoding="utf-8")
        self.assertNotIn('"${EXTRA_ARGS[@]}"\n', validate_text)
        self.assertIn('${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}', validate_text)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            bin_dir = tmp_dir / "bin"
            bin_dir.mkdir()
            log_file = tmp_dir / "invocations.jsonl"

            # Fake `cargo` and `python3` shims so validate.sh runs fast and records exact argv
            (bin_dir / "cargo").write_text(
                "#!/usr/bin/env python3\n"
                "import json, os, sys\n"
                "with open(os.environ['SHIM_LOG'], 'a', encoding='utf-8') as f:\n"
                "    f.write(json.dumps({'bin': 'cargo', 'argv': sys.argv[1:]}) + '\\n')\n",
                encoding="utf-8",
            )
            (bin_dir / "cargo").chmod(0o755)

            real_py = sys.executable
            # Let python3 run real python for shlex helper, but short-circuit run-tests.py --check-fmt/--check-clippy
            (bin_dir / "python3").write_text(
                f"#!{real_py}\n"
                "import json, os, subprocess, sys\n"
                "if len(sys.argv) >= 2 and sys.argv[1].endswith('run-tests.py'):\n"
                "    with open(os.environ['SHIM_LOG'], 'a', encoding='utf-8') as f:\n"
                "        f.write(json.dumps({'bin': 'run-tests.py', 'argv': sys.argv[2:]}) + '\\n')\n"
                "    sys.exit(0)\n"
                f"sys.exit(subprocess.call([{real_py!r}, *sys.argv[1:]]))\n",
                encoding="utf-8",
            )
            (bin_dir / "python3").chmod(0o755)

            base_env = os.environ.copy()
            base_env["PATH"] = f"{bin_dir}:{base_env.get('PATH', '')}"
            base_env["SHIM_LOG"] = str(log_file)
            base_env.pop("CARGO_EXTRA_ARGS", None)

            # 1) Unset CARGO_EXTRA_ARGS
            subprocess.run(
                ["bash", str(CI_DIR / "validate.sh")],
                cwd=REPO_ROOT,
                env=base_env,
                check=True,
                capture_output=True,
                text=True,
            )
            calls_unset = [
                json.loads(line)
                for line in log_file.read_text(encoding="utf-8").splitlines()
            ]
            cargo_unset = [c["argv"] for c in calls_unset if c["bin"] == "cargo"]
            self.assertEqual(
                cargo_unset,
                [
                    ["check", "--all-targets"],
                    ["check", "--no-default-features", "--all-targets"],
                ],
            )

            # 2) Quoted spaces + wildcard characters in CARGO_EXTRA_ARGS (must not split or glob)
            log_file.unlink()
            quoted_env = base_env.copy()
            quoted_env["CARGO_EXTRA_ARGS"] = (
                '--target-dir "/tmp/cargo cache dir" --cfg \'feature="a * b"\''
            )
            subprocess.run(
                ["bash", str(CI_DIR / "validate.sh")],
                cwd=REPO_ROOT,
                env=quoted_env,
                check=True,
                capture_output=True,
                text=True,
            )
            calls_quoted = [
                json.loads(line)
                for line in log_file.read_text(encoding="utf-8").splitlines()
            ]
            cargo_quoted = [c["argv"] for c in calls_quoted if c["bin"] == "cargo"]
            self.assertEqual(
                cargo_quoted,
                [
                    [
                        "check",
                        "--all-targets",
                        "--target-dir",
                        "/tmp/cargo cache dir",
                        "--cfg",
                        'feature="a * b"',
                    ],
                    [
                        "check",
                        "--no-default-features",
                        "--all-targets",
                        "--target-dir",
                        "/tmp/cargo cache dir",
                        "--cfg",
                        'feature="a * b"',
                    ],
                ],
            )


if __name__ == "__main__":
    unittest.main()
