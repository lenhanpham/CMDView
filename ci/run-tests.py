#!/usr/bin/env python3
"""CMDView multi-level, dependency-aware CI and local test runner.

Uses only the Python 3.11+ standard library (`tomllib`, `subprocess`, etc.) so
it runs identically on developer machines and GitHub Actions runners without
installing extra packages.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
import difflib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
import tomllib
import urllib.parse
import urllib.request


CI_DIR = Path(__file__).resolve().parent
DEFAULT_REPO_ROOT = CI_DIR.parent
DEFAULT_GROUPS_TOML = CI_DIR / "test-groups.toml"
DEFAULT_DEPS_TOML = CI_DIR / "test-dependencies.toml"

VALID_BACKENDS = ("gpu", "cpu")
VALID_LEVELS = ("automatic", "selective", "pr", "full")
ALL_OS_RUNNERS = ("ubuntu-latest", "windows-latest", "macos-latest")
VALID_OS_OVERRIDES = ("auto", "all", *ALL_OS_RUNNERS)


@dataclass(frozen=True)
class GroupSpec:
    name: str
    description: str
    backends: tuple[str, ...]
    filters: tuple[str, ...]
    full_suite: bool = False


@dataclass(frozen=True)
class CiConfig:
    groups: dict[str, GroupSpec]
    always_full: tuple[str, ...]
    ignore: tuple[str, ...]
    path_rules: tuple[tuple[str, tuple[str, ...]], ...]
    group_deps: dict[str, tuple[str, ...]]
    pr_extra_groups: tuple[str, ...]
    fallback: str


@dataclass(frozen=True)
class DiffResult:
    files: tuple[str, ...]
    diff_failed: bool
    source: str


@dataclass(frozen=True)
class TestPlan:
    requested_level: str
    effective_level: str
    selected_groups: tuple[str, ...]
    changed_files: tuple[str, ...]
    unmapped_files: tuple[str, ...]
    reasons: tuple[str, ...]
    os_matrix: tuple[str, ...]
    build_release: bool
    should_skip: bool


@dataclass(frozen=True)
class PlannedCommand:
    backend: str
    argv: tuple[str, ...]
    env_overrides: dict[str, str]
    groups: tuple[str, ...]


def normalize_rel_path(path: str) -> str:
    norm = path.strip().replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    return norm.lstrip("/")


def is_transient_bytecode_path(norm_path: str) -> bool:
    return (
        f"/{norm_path}".find("/__pycache__/") != -1
        or norm_path.endswith((".pyc", ".pyo", ".pyd"))
    )


def _translate_glob_body(pat: str) -> str:
    out: list[str] = []
    i = 0
    n = len(pat)
    while i < n:
        if pat.startswith("**/", i):
            if i == 0 or pat[i - 1] == "/":
                out.append("(?:.+/)?")
            else:
                out.append(".*/")
            i += 3
        elif pat.startswith("/**", i) and i + 3 == n:
            out.append("/.+")
            i += 3
        elif pat.startswith("/**", i) and i + 3 < n and pat[i + 3] == "/":
            out.append("(?:/|/.+/)")
            i += 4
        elif pat.startswith("**", i):
            out.append(".*")
            i += 2
        elif pat[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pat[i] == "?":
            out.append("[^/]")
            i += 1
        elif pat[i] == "{":
            end = pat.find("}", i + 1)
            if end != -1:
                alts = [
                    _translate_glob_body(part)
                    for part in pat[i + 1 : end].split(",")
                ]
                out.append("(?:" + "|".join(alts) + ")")
                i = end + 1
            else:
                out.append(re.escape("{"))
                i += 1
        else:
            out.append(re.escape(pat[i]))
            i += 1
    return "".join(out)


_GLOB_CACHE: dict[str, re.Pattern[str]] = {}


def glob_to_regex(pattern: str) -> re.Pattern[str]:
    norm = normalize_rel_path(pattern)
    cached = _GLOB_CACHE.get(norm)
    if cached is not None:
        return cached
    compiled = re.compile(r"\A" + _translate_glob_body(norm) + r"\Z")
    _GLOB_CACHE[norm] = compiled
    return compiled


def match_glob(path: str, pattern: str) -> bool:
    norm_path = normalize_rel_path(path)
    if not norm_path:
        return False
    return bool(glob_to_regex(pattern).match(norm_path))


def _validate_acyclic(group_deps: Mapping[str, Sequence[str]]) -> None:
    state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done

    def dfs(node: str, trail: list[str]) -> None:
        st = state.get(node, 0)
        if st == 1:
            cycle = " -> ".join([*trail, node])
            raise ValueError(f"Cycle in [group_dependencies]: {cycle}")
        if st == 2:
            return
        state[node] = 1
        for nxt in group_deps.get(node, ()):
            dfs(nxt, [*trail, node])
        state[node] = 2

    for g in group_deps:
        dfs(g, [])


def load_config(groups_path: Path, deps_path: Path) -> CiConfig:
    with groups_path.open("rb") as f:
        raw_groups_doc = tomllib.load(f)
    with deps_path.open("rb") as f:
        raw_deps_doc = tomllib.load(f)

    raw_groups = raw_groups_doc.get("groups")
    if not isinstance(raw_groups, dict) or not raw_groups:
        raise ValueError(f"No [groups.*] entries defined in {groups_path}")

    groups: dict[str, GroupSpec] = {}
    for name, entry in raw_groups.items():
        if not isinstance(entry, dict):
            raise ValueError(f"Group {name!r} must be a table")
        desc = str(entry.get("description", ""))
        backends = tuple(str(b) for b in entry.get("backends", ("gpu", "cpu")))
        if not backends or any(b not in VALID_BACKENDS for b in backends):
            raise ValueError(f"Group {name!r} has invalid backends {backends!r}")
        full_suite = bool(entry.get("full_suite", False))
        filters = tuple(str(flt) for flt in entry.get("filters", ()))
        if not full_suite and not filters:
            raise ValueError(
                f"Group {name!r} must specify non-empty filters unless full_suite = true"
            )
        groups[name] = GroupSpec(
            name=name,
            description=desc,
            backends=backends,
            filters=filters,
            full_suite=full_suite,
        )

    if "all" not in groups or not groups["all"].full_suite:
        raise ValueError("test-groups.toml must define [groups.all] with full_suite = true")

    def check_known(ref_groups: Sequence[str], context: str) -> tuple[str, ...]:
        out = tuple(str(g) for g in ref_groups)
        for g in out:
            if g not in groups:
                raise ValueError(f"Unknown test group {g!r} referenced in {context}")
        return out

    always_full = tuple(
        str(p) for p in raw_deps_doc.get("always_full", {}).get("paths", ())
    )
    ignore = tuple(str(p) for p in raw_deps_doc.get("ignore", {}).get("paths", ()))

    raw_paths = raw_deps_doc.get("paths", {})
    if not isinstance(raw_paths, dict):
        raise ValueError("[paths] in test-dependencies.toml must be a table")
    path_rules: list[tuple[str, tuple[str, ...]]] = []
    for pat, target_groups in raw_paths.items():
        if not isinstance(target_groups, list) or not target_groups:
            raise ValueError(f"[paths] rule {pat!r} must map to a non-empty group list")
        path_rules.append((str(pat), check_known(target_groups, f"[paths] {pat!r}")))

    raw_gdeps = raw_deps_doc.get("group_dependencies", {})
    group_deps: dict[str, tuple[str, ...]] = {}
    for src_group, dst_groups in raw_gdeps.items():
        if src_group not in groups:
            raise ValueError(
                f"Unknown source group {src_group!r} in [group_dependencies]"
            )
        group_deps[src_group] = check_known(
            dst_groups, f"[group_dependencies].{src_group}"
        )
    _validate_acyclic(group_deps)

    pr_extra = check_known(
        raw_deps_doc.get("pr_extra_groups", {}).get("groups", ()),
        "[pr_extra_groups]",
    )
    fallback = str(raw_deps_doc.get("policy", {}).get("fallback", "full"))
    if fallback != "full":
        raise ValueError(f"Unsupported [policy].fallback {fallback!r}; expected 'full'")

    return CiConfig(
        groups=groups,
        always_full=always_full,
        ignore=ignore,
        path_rules=tuple(path_rules),
        group_deps=group_deps,
        pr_extra_groups=pr_extra,
        fallback=fallback,
    )


def _run_git_lines(repo_root: Path, args: Sequence[str]) -> list[str] | None:
    try:
        proc = subprocess.run(
            ["git", "-c", "core.quotePath=false", *args],
            cwd=repo_root,
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return None
    if proc.returncode != 0:
        return None
    seen: set[str] = set()
    result: list[str] = []
    for raw in proc.stdout.splitlines():
        norm = normalize_rel_path(raw)
        if norm and not is_transient_bytecode_path(norm) and norm not in seen:
            seen.add(norm)
            result.append(norm)
    return result


def is_all_zero_sha(sha: str) -> bool:
    stripped = sha.strip()
    return bool(stripped) and set(stripped) == {"0"}


WorkflowRunsFetcher = Callable[[Mapping[str, str]], Sequence[Mapping[str, object]]]


def _git_commit_exists(repo_root: Path, sha: str) -> bool:
    if not sha or is_all_zero_sha(sha):
        return False
    try:
        proc = subprocess.run(
            ["git", "cat-file", "-e", f"{sha}^{{commit}}"],
            cwd=repo_root,
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return False
    return proc.returncode == 0


def fetch_github_push_workflow_runs(
    env: Mapping[str, str],
) -> list[dict[str, object]]:
    api_url = (
        env.get("GITHUB_API_URL", "https://api.github.com") or "https://api.github.com"
    ).rstrip("/")
    repo = env.get("GITHUB_REPOSITORY", "").strip()
    branch = env.get("GITHUB_REF_NAME", "").strip()
    token = env.get("GITHUB_TOKEN", "").strip()
    workflow_file = (
        env.get("WORKFLOW_FILE", "buildandtest.yml") or "buildandtest.yml"
    ).strip()

    wf_seg = urllib.parse.quote(workflow_file, safe="")
    br_seg = urllib.parse.quote(branch, safe="")
    url = (
        f"{api_url}/repos/{repo}/actions/workflows/{wf_seg}/runs"
        f"?branch={br_seg}&event=push&status=completed&per_page=50"
    )
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "CMDView-CI-Selector",
        },
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    runs = payload.get("workflow_runs")
    return runs if isinstance(runs, list) else []


def _resolve_push_baseline(
    repo_root: Path,
    env: Mapping[str, str],
    workflow_runs_fetcher: WorkflowRunsFetcher | None = None,
) -> tuple[str | None, bool, str]:
    explicit_green = env.get("LAST_SUCCESS_SHA", "").strip()
    if explicit_green and not is_all_zero_sha(explicit_green):
        if _git_commit_exists(repo_root, explicit_green):
            return explicit_green, False, f"last-success:{explicit_green[:12]}"
        return None, True, f"unreachable-last-success:{explicit_green[:12]}"

    in_gha = env.get("GITHUB_ACTIONS", "").strip().lower() == "true"
    if workflow_runs_fetcher is None and not in_gha:
        return None, False, "local-push"

    if workflow_runs_fetcher is None and in_gha:
        if not (
            env.get("GITHUB_TOKEN", "").strip()
            and env.get("GITHUB_REPOSITORY", "").strip()
            and env.get("GITHUB_REF_NAME", "").strip()
        ):
            return None, True, "missing-github-api-env"

    fetcher = workflow_runs_fetcher or fetch_github_push_workflow_runs
    try:
        runs = fetcher(env)
    except Exception as exc:
        return None, True, f"github-api-error:{type(exc).__name__}"

    current_run_id = env.get("GITHUB_RUN_ID", "").strip()
    saw_unsuccessful = False
    for run in runs:
        if not isinstance(run, Mapping):
            continue
        run_id = str(run.get("id", "")).strip()
        if current_run_id and run_id == current_run_id:
            continue
        conclusion = str(run.get("conclusion") or "").strip().lower()
        if not conclusion:
            continue
        head_sha = str(run.get("head_sha") or "").strip()
        if conclusion == "success":
            if _git_commit_exists(repo_root, head_sha):
                return head_sha, False, f"last-green:{head_sha[:12]}"
            continue
        if conclusion in (
            "failure",
            "cancelled",
            "timed_out",
            "action_required",
            "startup_failure",
        ):
            saw_unsuccessful = True

    if saw_unsuccessful:
        return None, True, "prior-push-failed-without-reachable-green-run"
    return None, False, "no-prior-push-runs"


def detect_changed_files(
    repo_root: Path,
    env: Mapping[str, str],
    workflow_runs_fetcher: WorkflowRunsFetcher | None = None,
) -> DiffResult:
    event_name = env.get("EVENT_NAME", "").strip()
    base_ref = env.get("BASE_REF", "").strip()
    before_sha = env.get("BEFORE_SHA", "").strip()
    after_sha = env.get("AFTER_SHA", "").strip()

    if event_name == "pull_request":
        candidates: list[tuple[str, list[str]]] = []
        if base_ref:
            candidates.append(
                (
                    f"origin/{base_ref}...HEAD",
                    ["diff", "--no-renames", "--name-only", f"origin/{base_ref}...HEAD"],
                )
            )
            candidates.append(
                (
                    f"{base_ref}...HEAD",
                    ["diff", "--no-renames", "--name-only", f"{base_ref}...HEAD"],
                )
            )
        if before_sha and after_sha and not is_all_zero_sha(before_sha):
            candidates.append(
                (
                    f"{before_sha}..{after_sha}",
                    ["diff", "--no-renames", "--name-only", f"{before_sha}..{after_sha}"],
                )
            )
        for label, git_args in candidates:
            lines = _run_git_lines(repo_root, git_args)
            if lines is not None:
                return DiffResult(files=tuple(lines), diff_failed=False, source=label)
        return DiffResult(files=(), diff_failed=True, source="pull_request-diff-failed")

    if event_name == "push":
        target = after_sha or "HEAD"
        green_sha, force_full, base_note = _resolve_push_baseline(
            repo_root, env, workflow_runs_fetcher
        )
        if force_full:
            return DiffResult(files=(), diff_failed=True, source=base_note)
        if green_sha:
            green_lines = _run_git_lines(
                repo_root,
                ["diff", "--no-renames", "--name-only", f"{green_sha}..{target}"],
            )
            if green_lines is None:
                return DiffResult(
                    files=(),
                    diff_failed=True,
                    source=f"green-diff-failed:{green_sha[:12]}",
                )
            combined = list(green_lines)
            if (
                before_sha
                and not is_all_zero_sha(before_sha)
                and before_sha != green_sha
            ):
                before_lines = _run_git_lines(
                    repo_root,
                    ["diff", "--no-renames", "--name-only", f"{before_sha}..{target}"],
                )
                if before_lines:
                    for item in before_lines:
                        if item not in combined:
                            combined.append(item)
            return DiffResult(
                files=tuple(combined),
                diff_failed=False,
                source=f"{green_sha[:12]}..{target[:12]}",
            )

        candidates = []
        if before_sha and not is_all_zero_sha(before_sha):
            candidates.append(
                (
                    f"{before_sha}..{target}",
                    ["diff", "--no-renames", "--name-only", f"{before_sha}..{target}"],
                )
            )
        candidates.extend(
            [
                (
                    f"origin/main...{target}",
                    ["diff", "--no-renames", "--name-only", f"origin/main...{target}"],
                ),
                (
                    f"origin/dev...{target}",
                    ["diff", "--no-renames", "--name-only", f"origin/dev...{target}"],
                ),
                (
                    f"{target}~1..{target}",
                    ["diff", "--no-renames", "--name-only", f"{target}~1..{target}"],
                ),
                (
                    f"show:{target}",
                    ["show", "--no-renames", "--pretty=format:", "--name-only", target],
                ),
            ]
        )
        for label, git_args in candidates:
            lines = _run_git_lines(repo_root, git_args)
            if lines is not None:
                return DiffResult(files=tuple(lines), diff_failed=False, source=label)
        return DiffResult(files=(), diff_failed=True, source="push-diff-failed")

    if event_name == "workflow_dispatch":
        target = after_sha or "HEAD"
        for label, git_args in (
            (
                f"{target}~1..{target}",
                ["diff", "--no-renames", "--name-only", f"{target}~1..{target}"],
            ),
            (
                f"show:{target}",
                ["show", "--no-renames", "--pretty=format:", "--name-only", target],
            ),
        ):
            lines = _run_git_lines(repo_root, git_args)
            if lines is not None:
                return DiffResult(files=tuple(lines), diff_failed=False, source=label)
        return DiffResult(
            files=(), diff_failed=True, source="workflow_dispatch-diff-failed"
        )

    # Local workstation
    tracked = _run_git_lines(repo_root, ["diff", "--no-renames", "--name-only", "HEAD"])
    untracked = _run_git_lines(
        repo_root, ["ls-files", "--others", "--exclude-standard"]
    )
    if tracked is not None and untracked is not None:
        combined = list(dict.fromkeys([*tracked, *untracked]))
        if combined:
            return DiffResult(
                files=tuple(combined), diff_failed=False, source="working-tree"
            )

    for label, git_args in (
        ("HEAD~1..HEAD", ["diff", "--no-renames", "--name-only", "HEAD~1..HEAD"]),
        ("show:HEAD", ["show", "--no-renames", "--pretty=format:", "--name-only", "HEAD"]),
    ):
        lines = _run_git_lines(repo_root, git_args)
        if lines is not None:
            return DiffResult(files=tuple(lines), diff_failed=False, source=label)

    return DiffResult(files=(), diff_failed=True, source="local-diff-failed")


def _expand_group_closure(config: CiConfig, seeds: Sequence[str]) -> tuple[str, ...]:
    active: set[str] = set()
    stack = list(seeds)
    while stack:
        grp = stack.pop()
        if grp in active:
            continue
        active.add(grp)
        for dep in config.group_deps.get(grp, ()):
            if dep not in active:
                stack.append(dep)
    # Preserve declaration order from test-groups.toml for deterministic commands.
    return tuple(g for g in config.groups if g in active and g != "all")


def _resolve_os_matrix(effective_level: str, os_override: str) -> tuple[str, ...]:
    override = (os_override or "auto").strip()
    if override not in VALID_OS_OVERRIDES:
        raise ValueError(
            f"Invalid os_override {override!r}; expected one of {VALID_OS_OVERRIDES}"
        )
    if effective_level == "skip":
        return ()
    if override in ALL_OS_RUNNERS:
        return (override,)
    if override == "all":
        return ALL_OS_RUNNERS
    if effective_level == "full":
        return ALL_OS_RUNNERS
    return ("ubuntu-latest",)


def _parse_group_tokens(raw_groups: Sequence[str]) -> list[str]:
    tokens: list[str] = []
    for item in raw_groups:
        for part in item.replace(",", " ").split():
            stripped = part.strip()
            if stripped and stripped not in tokens:
                tokens.append(stripped)
    return tokens


def select_test_plan(
    config: CiConfig,
    diff: DiffResult,
    requested_level: str = "automatic",
    event_name: str = "",
    os_override: str = "auto",
    explicit_groups: Sequence[str] = (),
) -> TestPlan:
    level = (requested_level or "automatic").strip().lower()
    if level not in VALID_LEVELS:
        raise ValueError(
            f"Invalid test level {requested_level!r}; expected one of {VALID_LEVELS}"
        )

    parsed_explicit = _parse_group_tokens(explicit_groups)
    if parsed_explicit:
        for g in parsed_explicit:
            if g not in config.groups:
                raise ValueError(f"Unknown explicit group {g!r}")
        if "all" in parsed_explicit:
            return TestPlan(
                requested_level=level,
                effective_level="full",
                selected_groups=("all",),
                changed_files=diff.files,
                unmapped_files=(),
                reasons=("Explicit group 'all' requested",),
                os_matrix=_resolve_os_matrix("full", os_override),
                build_release=True,
                should_skip=False,
            )
        expanded = _expand_group_closure(config, parsed_explicit)
        eff = "pr" if level == "pr" else "selective"
        return TestPlan(
            requested_level=level,
            effective_level=eff,
            selected_groups=expanded,
            changed_files=diff.files,
            unmapped_files=(),
            reasons=(f"Explicit groups requested: {', '.join(parsed_explicit)}",),
            os_matrix=_resolve_os_matrix(eff, os_override),
            build_release=False,
            should_skip=False,
        )

    if level == "full":
        return TestPlan(
            requested_level=level,
            effective_level="full",
            selected_groups=("all",),
            changed_files=diff.files,
            unmapped_files=(),
            reasons=("Full test level explicitly requested",),
            os_matrix=_resolve_os_matrix("full", os_override),
            build_release=True,
            should_skip=False,
        )

    if diff.diff_failed:
        return TestPlan(
            requested_level=level,
            effective_level="full",
            selected_groups=("all",),
            changed_files=diff.files,
            unmapped_files=(),
            reasons=(
                f"Git diff resolution failed ({diff.source}); falling back to full validation",
            ),
            os_matrix=_resolve_os_matrix("full", os_override),
            build_release=True,
            should_skip=False,
        )

    if not diff.files:
        return TestPlan(
            requested_level=level,
            effective_level="full",
            selected_groups=("all",),
            changed_files=(),
            unmapped_files=(),
            reasons=(
                f"No changed files detected from {diff.source}; falling back to full validation",
            ),
            os_matrix=_resolve_os_matrix("full", os_override),
            build_release=True,
            should_skip=False,
        )

    full_triggers: list[str] = []
    matched_groups: list[str] = []
    unmapped: list[str] = []
    reasons: list[str] = []

    for rel_file in diff.files:
        norm_file = normalize_rel_path(rel_file)
        if not norm_file or is_transient_bytecode_path(norm_file):
            continue
        if any(match_glob(norm_file, pat) for pat in config.always_full):
            full_triggers.append(norm_file)
            continue

        file_groups: list[str] = []
        for pat, grps in config.path_rules:
            if match_glob(norm_file, pat):
                for g in grps:
                    if g not in file_groups:
                        file_groups.append(g)

        if file_groups:
            for g in file_groups:
                if g not in matched_groups:
                    matched_groups.append(g)
            continue

        if any(match_glob(norm_file, pat) for pat in config.ignore):
            continue

        unmapped.append(norm_file)

    if full_triggers or unmapped:
        if full_triggers:
            preview = ", ".join(full_triggers[:5])
            suffix = "" if len(full_triggers) <= 5 else f" (+{len(full_triggers) - 5} more)"
            reasons.append(f"Layer 3 [always_full] path(s) modified: {preview}{suffix}")
        if unmapped:
            preview = ", ".join(unmapped[:5])
            suffix = "" if len(unmapped) <= 5 else f" (+{len(unmapped) - 5} more)"
            reasons.append(
                f"Unmapped path(s) modified ({preview}{suffix}); safe fallback to full suite"
            )
        return TestPlan(
            requested_level=level,
            effective_level="full",
            selected_groups=("all",),
            changed_files=diff.files,
            unmapped_files=tuple(unmapped),
            reasons=tuple(reasons),
            os_matrix=_resolve_os_matrix("full", os_override),
            build_release=True,
            should_skip=False,
        )

    if not matched_groups:
        return TestPlan(
            requested_level=level,
            effective_level="skip",
            selected_groups=(),
            changed_files=diff.files,
            unmapped_files=(),
            reasons=("Only ignored documentation/non-code files changed",),
            os_matrix=(),
            build_release=False,
            should_skip=True,
        )

    is_pr = level == "pr" or (level == "automatic" and event_name == "pull_request")
    effective_level = "pr" if is_pr else "selective"
    seeds = list(matched_groups)
    reasons.append(f"Direct path groups: {', '.join(matched_groups)}")
    if is_pr:
        for extra in config.pr_extra_groups:
            if extra not in seeds:
                seeds.append(extra)
        reasons.append(
            f"Layer 2 PR regression groups added: {', '.join(config.pr_extra_groups)}"
        )

    selected = _expand_group_closure(config, seeds)
    return TestPlan(
        requested_level=level,
        effective_level=effective_level,
        selected_groups=selected,
        changed_files=diff.files,
        unmapped_files=(),
        reasons=tuple(reasons),
        os_matrix=_resolve_os_matrix(effective_level, os_override),
        build_release=False,
        should_skip=False,
    )


def has_cargo_nextest() -> bool:
    try:
        proc = subprocess.run(
            ["cargo", "nextest", "--version"],
            check=False,
            capture_output=True,
            text=True,
        )
        return proc.returncode == 0
    except OSError:
        return False


def build_backend_commands(
    config: CiConfig,
    plan: TestPlan,
    backend: str = "all",
    runner: str = "auto",
    extra_cargo_args: Sequence[str] = (),
) -> list[PlannedCommand]:
    if backend == "all":
        target_backends = VALID_BACKENDS
    elif backend in VALID_BACKENDS:
        target_backends = (backend,)
    else:
        raise ValueError(f"Invalid backend {backend!r}; expected 'all', 'gpu', or 'cpu'")

    resolved_runner = runner
    if resolved_runner == "auto":
        resolved_runner = "nextest" if has_cargo_nextest() else "cargo"
    if resolved_runner not in ("nextest", "cargo"):
        raise ValueError(
            f"Invalid runner {runner!r}; expected 'auto', 'nextest', or 'cargo'"
        )

    if plan.should_skip or not plan.selected_groups:
        return []

    commands: list[PlannedCommand] = []
    for b in target_backends:
        active_groups = tuple(
            g for g in plan.selected_groups if b in config.groups[g].backends
        )
        if not active_groups:
            continue

        feature_args = ("--no-default-features",) if b == "cpu" else ()
        env_overrides = {"CMDVIEW_ALLOW_SOFTWARE_GPU": "1"} if b == "gpu" else {}
        is_full = any(config.groups[g].full_suite for g in active_groups)

        if is_full:
            if resolved_runner == "nextest":
                argv = (
                    "cargo",
                    "nextest",
                    "run",
                    *feature_args,
                    *extra_cargo_args,
                    "--no-fail-fast",
                )
            else:
                argv = ("cargo", "test", *feature_args, *extra_cargo_args)
        else:
            filters: list[str] = []
            for g in active_groups:
                for flt in config.groups[g].filters:
                    if flt not in filters:
                        filters.append(flt)
            if not filters:
                continue
            if resolved_runner == "nextest":
                expr = " | ".join(f"test(/^{flt}/)" for flt in filters)
                argv = (
                    "cargo",
                    "nextest",
                    "run",
                    *feature_args,
                    *extra_cargo_args,
                    "--no-fail-fast",
                    "-E",
                    expr,
                )
            else:
                argv = (
                    "cargo",
                    "test",
                    *feature_args,
                    *extra_cargo_args,
                    "--",
                    *filters,
                )

        commands.append(
            PlannedCommand(
                backend=b,
                argv=argv,
                env_overrides=env_overrides,
                groups=active_groups,
            )
        )

    return commands


def write_github_outputs(output_path: Path, plan: TestPlan) -> None:
    lines = [
        f"effective_level={plan.effective_level}",
        f"should_skip={'true' if plan.should_skip else 'false'}",
        f"build_release={'true' if plan.build_release else 'false'}",
        f"os_matrix={json.dumps(list(plan.os_matrix))}",
        f"selected_groups={','.join(plan.selected_groups)}",
    ]
    with output_path.open("a", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")


def format_step_summary(
    plan: TestPlan,
    commands: Sequence[PlannedCommand],
    results: Sequence[tuple[PlannedCommand, int, float]] | None = None,
) -> str:
    md = [
        "### CMDView Test Selection Summary",
        "",
        f"- **Requested level:** `{plan.requested_level}`",
        f"- **Effective level:** `{plan.effective_level}`",
        f"- **Selected groups:** `{', '.join(plan.selected_groups) if plan.selected_groups else '(none - skipped)'}`",
        f"- **OS matrix:** `{', '.join(plan.os_matrix) if plan.os_matrix else '(skipped)'}`",
        f"- **Release build gate:** `{'enabled' if plan.build_release else 'skipped (fast CI)'}`",
        f"- **Changed files considered:** `{len(plan.changed_files)}`",
    ]
    for reason in plan.reasons:
        md.append(f"- **Reason:** {reason}")

    if results is not None:
        md.extend(
            [
                "",
                "| Backend | Groups | Status | Duration | Command |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for cmd, rc, elapsed in results:
            status = "PASS" if rc == 0 else f"FAIL (exit {rc})"
            cmd_str = " ".join(shlex.quote(a) for a in cmd.argv)
            md.append(
                f"| `{cmd.backend}` | `{', '.join(cmd.groups)}` | {status} | {elapsed:.1f}s | `{cmd_str}` |"
            )
    elif commands:
        md.extend(["", "**Planned commands:**"])
        for cmd in commands:
            cmd_str = " ".join(shlex.quote(a) for a in cmd.argv)
            md.append(f"- `{cmd.backend}` (`{', '.join(cmd.groups)}`): `{cmd_str}`")

    return "\n".join(md) + "\n"


def _append_step_summary(markdown: str) -> None:
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
    if not summary_path:
        return
    with Path(summary_path).open("a", encoding="utf-8") as f:
        f.write(markdown + "\n")


_HUNK_HEADER_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


def parse_unified_zero_changed_lines(diff_text: str) -> dict[str, set[int]]:
    changed: dict[str, set[int]] = {}
    current_file: str | None = None
    for raw_line in diff_text.splitlines():
        if raw_line.startswith("+++ "):
            target = raw_line[4:].strip()
            if target == "/dev/null":
                current_file = None
            elif target.startswith("b/"):
                current_file = normalize_rel_path(target[2:])
            else:
                current_file = normalize_rel_path(target)
            continue
        if current_file is None or not raw_line.startswith("@@ "):
            continue
        match = _HUNK_HEADER_RE.match(raw_line)
        if not match:
            continue
        start = int(match.group(1))
        count = int(match.group(2)) if match.group(2) is not None else 1
        if count <= 0:
            continue
        bucket = changed.setdefault(current_file, set())
        bucket.update(range(start, start + count))
    return changed


def _run_git_diff_u0_rs(repo_root: Path, range_arg: str | None) -> str | None:
    cmd = ["git", "-c", "core.quotePath=false", "diff", "-U0"]
    if range_arg is not None:
        cmd.append(range_arg)
    else:
        cmd.append("HEAD")
    cmd.extend(["--", "*.rs"])
    try:
        proc = subprocess.run(
            cmd,
            cwd=repo_root,
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return None
    return proc.stdout if proc.returncode == 0 else None


def _run_git_added_rs(repo_root: Path, range_arg: str | None) -> list[str]:
    args = ["diff", "--diff-filter=A", "--name-only"]
    args.append(range_arg if range_arg is not None else "HEAD")
    args.extend(["--", "*.rs"])
    return _run_git_lines(repo_root, args) or []


def detect_changed_rust_lines(
    repo_root: Path,
    env: Mapping[str, str],
    workflow_runs_fetcher: WorkflowRunsFetcher | None = None,
) -> dict[str, set[int] | None]:
    event_name = env.get("EVENT_NAME", "").strip()
    base_ref = env.get("BASE_REF", "").strip()
    before_sha = env.get("BEFORE_SHA", "").strip()
    after_sha = env.get("AFTER_SHA", "").strip()

    diff_texts: list[tuple[str | None, str]] = []
    include_untracked = False

    if event_name == "pull_request":
        ranges: list[str] = []
        if base_ref:
            ranges.extend([f"origin/{base_ref}...HEAD", f"{base_ref}...HEAD"])
        if before_sha and after_sha and not is_all_zero_sha(before_sha):
            ranges.append(f"{before_sha}..{after_sha}")
        for r in ranges:
            dt = _run_git_diff_u0_rs(repo_root, r)
            if dt is not None:
                diff_texts.append((r, dt))
                break
        if not diff_texts:
            print("[validate][WARN] Unable to resolve pull_request Git diff for .rs lines.")
    elif event_name == "push":
        target = after_sha or "HEAD"
        green_sha, _, _ = _resolve_push_baseline(
            repo_root, env, workflow_runs_fetcher
        )
        if green_sha:
            green_range = f"{green_sha}..{target}"
            dt_green = _run_git_diff_u0_rs(repo_root, green_range)
            if dt_green is not None:
                diff_texts.append((green_range, dt_green))
            if (
                before_sha
                and not is_all_zero_sha(before_sha)
                and before_sha != green_sha
            ):
                before_range = f"{before_sha}..{target}"
                dt_before = _run_git_diff_u0_rs(repo_root, before_range)
                if dt_before is not None:
                    diff_texts.append((before_range, dt_before))
        if not diff_texts:
            ranges = []
            if before_sha and not is_all_zero_sha(before_sha):
                ranges.append(f"{before_sha}..{target}")
            ranges.extend(
                [
                    f"origin/main...{target}",
                    f"origin/dev...{target}",
                    f"{target}~1..{target}",
                ]
            )
            for r in ranges:
                dt = _run_git_diff_u0_rs(repo_root, r)
                if dt is not None:
                    diff_texts.append((r, dt))
                    break
        if not diff_texts:
            print("[validate][WARN] Unable to resolve push Git diff for .rs lines.")
    elif event_name == "workflow_dispatch":
        target = after_sha or "HEAD"
        r = f"{target}~1..{target}"
        dt = _run_git_diff_u0_rs(repo_root, r)
        if dt is not None:
            diff_texts.append((r, dt))
    else:
        tracked_any = _run_git_lines(repo_root, ["diff", "--name-only", "HEAD"])
        untracked_any = _run_git_lines(
            repo_root, ["ls-files", "--others", "--exclude-standard"]
        )
        working_tree_dirty = bool(tracked_any) or bool(untracked_any)
        if working_tree_dirty:
            include_untracked = True
            dt = _run_git_diff_u0_rs(repo_root, None)
            if dt is not None:
                diff_texts.append((None, dt))
        else:
            r = "HEAD~1..HEAD"
            dt = _run_git_diff_u0_rs(repo_root, r)
            if dt is not None:
                diff_texts.append((r, dt))

    line_map: dict[str, set[int] | None] = {}
    for _, dt in diff_texts:
        if not dt:
            continue
        for rel_path, lines in parse_unified_zero_changed_lines(dt).items():
            if rel_path.endswith(".rs") and (repo_root / rel_path).is_file():
                existing = line_map.get(rel_path)
                if existing is None and rel_path in line_map:
                    continue
                bucket = line_map.setdefault(rel_path, set())
                if bucket is not None:
                    bucket.update(lines)

    if diff_texts:
        for r, _ in diff_texts:
            for added_rel in _run_git_added_rs(repo_root, r):
                if added_rel.endswith(".rs") and (repo_root / added_rel).is_file():
                    line_map[added_rel] = None
    elif include_untracked:
        for added_rel in _run_git_added_rs(repo_root, None):
            if added_rel.endswith(".rs") and (repo_root / added_rel).is_file():
                line_map[added_rel] = None

    if include_untracked:
        untracked_rs = _run_git_lines(
            repo_root, ["ls-files", "--others", "--exclude-standard", "--", "*.rs"]
        )
        if untracked_rs:
            for rel_path in untracked_rs:
                if rel_path.endswith(".rs") and (repo_root / rel_path).is_file():
                    line_map[rel_path] = None

    return line_map


def find_unformatted_changed_lines(
    source_text: str,
    formatted_text: str,
    changed_lines: set[int] | None,
) -> list[int]:
    src_lines = source_text.splitlines()
    fmt_lines = formatted_text.splitlines()
    if src_lines == fmt_lines:
        return []

    matcher = difflib.SequenceMatcher(None, src_lines, fmt_lines, autojunk=False)
    offending: set[int] = set()
    max_line = max(1, len(src_lines))
    for tag, i1, i2, _, _ in matcher.get_opcodes():
        if tag == "equal":
            continue
        start_line = min(max_line, i1 + 1)
        end_line = min(max_line, max(i1 + 1, i2))
        if changed_lines is None:
            offending.add(start_line)
        else:
            for ln in range(start_line, end_line + 1):
                if ln in changed_lines:
                    offending.add(ln)
    return sorted(offending)


def _truthy_env(value: str) -> bool:
    return value.strip().lower() in ("1", "true", "yes", "on")


def run_fmt_check(
    repo_root: Path,
    env: Mapping[str, str],
    enforce: bool | None = None,
) -> int:
    scope = (env.get("FMT_SCOPE", "diff") or "diff").strip().lower()
    if scope not in ("diff", "file", "all"):
        raise ValueError(f"Invalid FMT_SCOPE {scope!r}; expected 'diff', 'file', or 'all'")
    strict = (
        enforce
        if enforce is not None
        else (_truthy_env(env.get("FMT_ENFORCE", "0")) or scope == "all")
    )

    if scope == "all":
        proc = subprocess.run(
            ["cargo", "fmt", "--all", "--", "--check"],
            cwd=repo_root,
            check=False,
        )
        return proc.returncode if strict else 0

    changed_map = detect_changed_rust_lines(repo_root, env)
    if not changed_map:
        print("[validate] No changed .rs lines detected for rustfmt check.")
        return 0

    in_gha = env.get("GITHUB_ACTIONS", "").strip().lower() == "true"
    issues: list[tuple[str, list[int], bool]] = []
    for rel_path, changed_lines in sorted(changed_map.items()):
        full_path = repo_root / rel_path
        if not full_path.is_file():
            continue
        source_text = full_path.read_text(encoding="utf-8")
        # Pipe via stdin so `FMT_SCOPE=file` and `FMT_SCOPE=diff` check this file
        # in isolation without recursing into untouched `mod child;` files on disk.
        proc = subprocess.run(
            ["rustfmt", "--edition", "2024", "--emit", "stdout"],
            cwd=repo_root,
            input=source_text,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            sys.stderr.write(proc.stderr)
            return proc.returncode
        effective_lines = None if scope == "file" else changed_lines
        is_new_file = changed_lines is None
        bad_lines = find_unformatted_changed_lines(
            source_text, proc.stdout, effective_lines
        )
        if bad_lines:
            file_strict = strict or is_new_file
            issues.append((rel_path, bad_lines, file_strict))
            preview = ", ".join(str(x) for x in bad_lines[:6])
            suffix = "" if len(bad_lines) <= 6 else f" (+{len(bad_lines) - 6} more)"
            msg = f"rustfmt would reformat line(s) {preview}{suffix} in {rel_path}"
            if in_gha and not file_strict:
                print(f"::warning file={rel_path},line={bad_lines[0]}::{msg}")
            else:
                level_tag = "ERROR" if file_strict else "WARN"
                print(f"[validate][{level_tag}] {msg}")

    if any(file_strict for _, _, file_strict in issues):
        return 1
    if not issues:
        print(f"[validate] rustfmt clean across {len(changed_map)} changed .rs file(s).")
    return 0


def _collect_clippy_json_matches(
    lines: Iterable[str],
    changed_lines_by_file: Mapping[str, set[int] | None],
) -> list[tuple[str, str, int, bool]]:
    norm_map: dict[str, set[int] | None] = {
        normalize_rel_path(path): line_set
        for path, line_set in changed_lines_by_file.items()
    }
    if not norm_map:
        return []

    matched: list[tuple[str, str, int, bool]] = []
    seen: set[str] = set()
    for raw in lines:
        stripped = raw.strip()
        if not stripped.startswith("{"):
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if obj.get("reason") != "compiler-message":
            continue
        msg = obj.get("message")
        if not isinstance(msg, dict) or msg.get("level") != "warning":
            continue

        spans = msg.get("spans")
        if not isinstance(spans, list):
            continue

        hit_file = ""
        hit_line = 1
        hit_new = False
        hit = False
        for span in spans:
            if not isinstance(span, dict):
                continue
            fn = normalize_rel_path(str(span.get("file_name", "")))
            if fn not in norm_map:
                continue
            allowed_lines = norm_map[fn]
            ls = int(span.get("line_start", 0))
            le = int(span.get("line_end", ls))
            if allowed_lines is None or any(
                ln in allowed_lines for ln in range(ls, le + 1)
            ):
                hit = True
                hit_file = fn
                hit_line = max(1, ls)
                hit_new = allowed_lines is None
                break

        if hit:
            rendered = str(msg.get("rendered") or msg.get("message") or "").rstrip()
            if rendered and rendered not in seen:
                seen.add(rendered)
                matched.append((rendered, hit_file, hit_line, hit_new))

    return matched


def filter_clippy_json_stream(
    lines: Iterable[str],
    changed_lines_by_file: Mapping[str, set[int] | None],
) -> list[str]:
    return [
        rendered
        for rendered, _, _, _ in _collect_clippy_json_matches(
            lines, changed_lines_by_file
        )
    ]


def _extract_json_errors(lines: Iterable[str]) -> list[str]:
    errors: list[str] = []
    seen: set[str] = set()
    for raw in lines:
        stripped = raw.strip()
        if not stripped.startswith("{"):
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if obj.get("reason") != "compiler-message":
            continue
        msg = obj.get("message")
        if not isinstance(msg, dict) or msg.get("level") != "error":
            continue
        rendered = str(msg.get("rendered") or msg.get("message") or "").rstrip()
        if rendered and rendered not in seen:
            seen.add(rendered)
            errors.append(rendered)
    return errors


def run_clippy_check(
    repo_root: Path,
    env: Mapping[str, str],
    extra_cargo_args: Sequence[str] = (),
    enforce_style: bool | None = None,
) -> int:
    scope = (env.get("CLIPPY_SCOPE", "diff") or "diff").strip().lower()
    if scope not in ("diff", "all"):
        raise ValueError(f"Invalid CLIPPY_SCOPE {scope!r}; expected 'diff' or 'all'")
    strict_style = (
        enforce_style
        if enforce_style is not None
        else (_truthy_env(env.get("CLIPPY_STYLE_ENFORCE", "0")) or scope == "all")
    )

    configs: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("gpu", ()),
        ("cpu", ("--no-default-features",)),
    )

    if scope == "all":
        for label, feat_args in configs:
            cmd = [
                "cargo",
                "clippy",
                "--all-targets",
                *feat_args,
                *extra_cargo_args,
                "--",
                "-D",
                "warnings",
            ]
            print(f"[validate] Running strict Clippy ({label}): {' '.join(cmd)}", flush=True)
            proc = subprocess.run(cmd, cwd=repo_root, check=False)
            if proc.returncode != 0:
                return proc.returncode
        return 0

    in_gha = env.get("GITHUB_ACTIONS", "").strip().lower() == "true"
    changed_map = detect_changed_rust_lines(repo_root, env)
    diff_warnings: list[tuple[str, str, int, bool]] = []
    seen_warnings: set[str] = set()

    for label, feat_args in configs:
        cmd = [
            "cargo",
            "clippy",
            "--all-targets",
            *feat_args,
            *extra_cargo_args,
            "--message-format=json",
            "--",
            "-D",
            "clippy::correctness",
            "-D",
            "clippy::mod_module_files",
        ]
        print(
            f"[validate] Running Clippy correctness + module layout ({label})...",
            flush=True,
        )
        proc = subprocess.run(
            cmd,
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        json_lines = proc.stdout.splitlines()
        if proc.returncode != 0:
            for err in _extract_json_errors(json_lines):
                sys.stderr.write(err + "\n")
            if proc.stderr:
                sys.stderr.write(proc.stderr)
            return proc.returncode

        for item in _collect_clippy_json_matches(json_lines, changed_map):
            rendered = item[0]
            if rendered not in seen_warnings:
                seen_warnings.add(rendered)
                diff_warnings.append(item)

    if diff_warnings:
        any_strict = strict_style or any(is_new for _, _, _, is_new in diff_warnings)
        tag = "ERROR" if any_strict else "WARN"
        print(
            f"[validate][{tag}] {len(diff_warnings)} Clippy style warning(s) overlap changed .rs lines:"
        )
        for rendered, hit_file, hit_line, is_new in diff_warnings:
            first_headline = rendered.splitlines()[0] if rendered else "Clippy warning"
            if in_gha and not (strict_style or is_new):
                print(f"::warning file={hit_file},line={hit_line}::{first_headline}")
            print(rendered)
        if any_strict:
            return 1
    else:
        print("[validate] Clippy clean (zero correctness/layout errors and zero new diff warnings).")

    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="CMDView dependency-aware multi-level test runner"
    )
    parser.add_argument(
        "--level",
        choices=VALID_LEVELS,
        default=os.environ.get("TEST_LEVEL", "automatic").strip() or "automatic",
        help="Test selection level (default: $TEST_LEVEL or 'automatic')",
    )
    parser.add_argument(
        "--backend",
        choices=("all", "gpu", "cpu"),
        default="all",
        help="Target feature configuration(s) to execute",
    )
    parser.add_argument(
        "--runner",
        choices=("auto", "nextest", "cargo"),
        default="auto",
        help="Test runner binary (auto prefers cargo-nextest when installed)",
    )
    parser.add_argument(
        "--os-override",
        choices=VALID_OS_OVERRIDES,
        default=os.environ.get("OS_OVERRIDE", "auto").strip() or "auto",
        help="Override CI OS matrix selection",
    )
    parser.add_argument(
        "--files",
        nargs="*",
        default=None,
        help="Explicit changed file list (overrides Git diff discovery)",
    )
    parser.add_argument(
        "--groups",
        nargs="*",
        default=(),
        help="Explicit test group names (comma- or space-separated)",
    )
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="Compute and print test selection plan without executing tests",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned test commands without executing them",
    )
    parser.add_argument(
        "--github-output",
        type=Path,
        default=None,
        help="Append GitHub Actions job outputs to the given $GITHUB_OUTPUT file",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=DEFAULT_REPO_ROOT,
        help="Repository root directory",
    )
    parser.add_argument(
        "--check-fmt",
        action="store_true",
        help="Run diff-aware (or FMT_SCOPE=all) rustfmt validation",
    )
    parser.add_argument(
        "--enforce-fmt",
        action="store_true",
        help="Exit non-zero when rustfmt differences overlap changed lines",
    )
    parser.add_argument(
        "--check-clippy",
        action="store_true",
        help="Run dual-backend Clippy correctness + diff-aware warning validation",
    )
    parser.add_argument(
        "--enforce-clippy-style",
        action="store_true",
        help="Exit non-zero when Clippy style warnings overlap changed lines",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    extra_cargo_args = tuple(shlex.split(os.environ.get("CARGO_EXTRA_ARGS", "")))

    if args.check_fmt:
        return run_fmt_check(
            repo_root,
            os.environ,
            enforce=True if args.enforce_fmt else None,
        )

    if args.check_clippy:
        return run_clippy_check(
            repo_root,
            os.environ,
            extra_cargo_args=extra_cargo_args,
            enforce_style=True if args.enforce_clippy_style else None,
        )

    groups_toml = repo_root / "ci" / "test-groups.toml"
    deps_toml = repo_root / "ci" / "test-dependencies.toml"
    config = load_config(
        groups_toml if groups_toml.is_file() else DEFAULT_GROUPS_TOML,
        deps_toml if deps_toml.is_file() else DEFAULT_DEPS_TOML,
    )

    if args.files is not None:
        diff = DiffResult(
            files=tuple(normalize_rel_path(f) for f in args.files if normalize_rel_path(f)),
            diff_failed=False,
            source="--files",
        )
    elif args.groups or args.level == "full":
        diff = DiffResult(files=(), diff_failed=False, source="explicit-override")
    else:
        diff = detect_changed_files(repo_root, os.environ)

    event_name = os.environ.get("EVENT_NAME", "").strip()
    plan = select_test_plan(
        config=config,
        diff=diff,
        requested_level=args.level,
        event_name=event_name,
        os_override=args.os_override,
        explicit_groups=args.groups,
    )

    if args.github_output is not None:
        write_github_outputs(args.github_output, plan)

    commands = build_backend_commands(
        config=config,
        plan=plan,
        backend=args.backend,
        runner=args.runner,
        extra_cargo_args=extra_cargo_args,
    )

    print(f"[ci] Requested level : {plan.requested_level}")
    print(f"[ci] Effective level : {plan.effective_level}")
    print(
        f"[ci] Selected groups : {', '.join(plan.selected_groups) if plan.selected_groups else '(none)'}"
    )
    print(
        f"[ci] OS matrix       : {', '.join(plan.os_matrix) if plan.os_matrix else '(skipped)'}"
    )
    print(f"[ci] Build release   : {plan.build_release}")
    for reason in plan.reasons:
        print(f"[ci] Reason          : {reason}")

    if args.plan_only or args.dry_run:
        for cmd in commands:
            env_prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in cmd.env_overrides.items())
            cmd_str = " ".join(shlex.quote(a) for a in cmd.argv)
            prefix = f"{env_prefix} " if env_prefix else ""
            print(f"[ci] Command ({cmd.backend})  : {prefix}{cmd_str}")
        _append_step_summary(format_step_summary(plan, commands))
        return 0

    if not commands:
        print("[ci] Nothing to execute for selected backend(s).")
        _append_step_summary(format_step_summary(plan, commands, results=[]))
        return 0

    results: list[tuple[PlannedCommand, int, float]] = []
    overall_rc = 0
    for cmd in commands:
        cmd_env = os.environ.copy()
        for k, v in cmd.env_overrides.items():
            cmd_env.setdefault(k, v)
        cmd_str = " ".join(shlex.quote(a) for a in cmd.argv)
        print(f"\n[ci] >>> Running [{cmd.backend}] ({', '.join(cmd.groups)}): {cmd_str}", flush=True)
        t0 = time.monotonic()
        proc = subprocess.run(cmd.argv, cwd=repo_root, env=cmd_env, check=False)
        elapsed = time.monotonic() - t0
        results.append((cmd, proc.returncode, elapsed))
        if proc.returncode != 0 and overall_rc == 0:
            overall_rc = proc.returncode

    _append_step_summary(format_step_summary(plan, commands, results=results))
    return overall_rc


if __name__ == "__main__":
    sys.exit(main())
