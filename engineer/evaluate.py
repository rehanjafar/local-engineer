"""MLE-grade local coding evaluation harness with deterministic mock and live Ollama modes."""

from __future__ import annotations

import platform
import statistics
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from . import checks, macos, models, repo, worker
from .store import Store

SUITE_VERSION = "2.0"

SUITE: list[dict[str, Any]] = [
    {
        "name": "bugfix-pricing",
        "category": "bugfix",
        "source": "pricing.py",
        "broken": (
            "from decimal import Decimal, ROUND_HALF_UP\n\n"
            "def cart_total(prices: list[str], discount_pct: int = 0) -> str:\n"
            "    subtotal = sum((Decimal(p) for p in prices), Decimal('0'))\n"
            "    discounted = subtotal * (Decimal('100') + Decimal(discount_pct)) / Decimal('100')\n"
            "    return str(discounted.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP))\n"
        ),
        "solution": (
            "from decimal import Decimal, ROUND_HALF_UP\n\n"
            "def cart_total(prices: list[str], discount_pct: int = 0) -> str:\n"
            "    if not 0 <= discount_pct <= 100:\n"
            "        raise ValueError('discount_pct must be between 0 and 100')\n"
            "    subtotal = sum((Decimal(p) for p in prices), Decimal('0'))\n"
            "    discounted = subtotal * (Decimal('100') - Decimal(discount_pct)) / Decimal('100')\n"
            "    return str(discounted.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP))\n"
        ),
        "test_name": "test_pricing.py",
        "test": (
            "import unittest\n"
            "from pricing import cart_total\n\n"
            "class TestPricing(unittest.TestCase):\n"
            "    def test_discount_and_rounding(self):\n"
            "        self.assertEqual(cart_total(['10.00', '5.55'], 10), '14.00')\n"
            "        self.assertEqual(cart_total(['19.99'], 0), '19.99')\n"
            "        self.assertEqual(cart_total([], 25), '0.00')\n"
            "    def test_invalid_discount_raises(self):\n"
            "        with self.assertRaises(ValueError):\n"
            "            cart_total(['10.00'], -5)\n"
            "        with self.assertRaises(ValueError):\n"
            "            cart_total(['10.00'], 105)\n"
        ),
        "check": [sys.executable, "-m", "unittest", "-v"],
        "objective": (
            "Fix cart_total in pricing.py so discount_pct subtracts the discount instead of adding it, "
            "and raise ValueError if discount_pct is outside 0..100. Keep Decimal ROUND_HALF_UP rounding."
        ),
    },
    {
        "name": "algo-lower-bound",
        "category": "algorithm",
        "source": "search.py",
        "broken": (
            "def lower_bound(nums: list[int], target: int) -> int:\n"
            "    lo, hi = 0, len(nums) - 1\n"
            "    while lo < hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        if nums[mid] <= target:\n"
            "            lo = mid + 1\n"
            "        else:\n"
            "            hi = mid\n"
            "    return lo\n"
        ),
        "solution": (
            "def lower_bound(nums: list[int], target: int) -> int:\n"
            "    lo, hi = 0, len(nums)\n"
            "    while lo < hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        if nums[mid] < target:\n"
            "            lo = mid + 1\n"
            "        else:\n"
            "            hi = mid\n"
            "    return lo\n"
        ),
        "test_name": "test_search.py",
        "test": (
            "import unittest\n"
            "from search import lower_bound\n\n"
            "class TestSearch(unittest.TestCase):\n"
            "    def test_duplicates_and_bounds(self):\n"
            "        self.assertEqual(lower_bound([1, 2, 2, 2, 5], 2), 1)\n"
            "        self.assertEqual(lower_bound([1, 3, 5], 6), 3)\n"
            "        self.assertEqual(lower_bound([1, 3, 5], 0), 0)\n"
            "        self.assertEqual(lower_bound([], 10), 0)\n"
        ),
        "check": [sys.executable, "-m", "unittest", "-v"],
        "objective": (
            "Fix lower_bound(nums, target) in search.py to return the first index where nums[i] >= target "
            "(or len(nums) if all elements are smaller), handling duplicates and empty lists."
        ),
    },
    {
        "name": "algo-lru-cache",
        "category": "algorithm",
        "source": "lru.py",
        "broken": (
            "from collections import OrderedDict\n\n"
            "class LRUCache:\n"
            "    def __init__(self, capacity: int) -> None:\n"
            "        if capacity <= 0:\n"
            "            raise ValueError('capacity must be positive')\n"
            "        self.capacity = capacity\n"
            "        self._data: OrderedDict[str, int] = OrderedDict()\n\n"
            "    def get(self, key: str) -> int | None:\n"
            "        if key not in self._data:\n"
            "            return None\n"
            "        return self._data[key]\n\n"
            "    def put(self, key: str, value: int) -> None:\n"
            "        self._data[key] = value\n"
            "        if len(self._data) > self.capacity:\n"
            "            self._data.popitem(last=True)\n"
        ),
        "solution": (
            "from collections import OrderedDict\n\n"
            "class LRUCache:\n"
            "    def __init__(self, capacity: int) -> None:\n"
            "        if capacity <= 0:\n"
            "            raise ValueError('capacity must be positive')\n"
            "        self.capacity = capacity\n"
            "        self._data: OrderedDict[str, int] = OrderedDict()\n\n"
            "    def get(self, key: str) -> int | None:\n"
            "        if key not in self._data:\n"
            "            return None\n"
            "        self._data.move_to_end(key)\n"
            "        return self._data[key]\n\n"
            "    def put(self, key: str, value: int) -> None:\n"
            "        if key in self._data:\n"
            "            self._data.move_to_end(key)\n"
            "        self._data[key] = value\n"
            "        if len(self._data) > self.capacity:\n"
            "            self._data.popitem(last=False)\n"
        ),
        "test_name": "test_lru.py",
        "test": (
            "import unittest\n"
            "from lru import LRUCache\n\n"
            "class TestLRU(unittest.TestCase):\n"
            "    def test_eviction_and_recency(self):\n"
            "        cache = LRUCache(2)\n"
            "        cache.put('a', 1)\n"
            "        cache.put('b', 2)\n"
            "        self.assertEqual(cache.get('a'), 1)\n"
            "        cache.put('c', 3)\n"
            "        self.assertIsNone(cache.get('b'))\n"
            "        self.assertEqual(cache.get('a'), 1)\n"
            "        self.assertEqual(cache.get('c'), 3)\n"
            "    def test_update_refreshes_recency(self):\n"
            "        cache = LRUCache(2)\n"
            "        cache.put('a', 1)\n"
            "        cache.put('b', 2)\n"
            "        cache.put('a', 10)\n"
            "        cache.put('c', 3)\n"
            "        self.assertIsNone(cache.get('b'))\n"
            "        self.assertEqual(cache.get('a'), 10)\n"
        ),
        "check": [sys.executable, "-m", "unittest", "-v"],
        "objective": (
            "Fix LRUCache in lru.py so get() and put() refresh key recency and put() evicts "
            "the least-recently-used key when capacity is exceeded."
        ),
    },
    {
        "name": "parsing-semver",
        "category": "parsing",
        "source": "semver.py",
        "broken": (
            "def parse_semver(text: str) -> tuple[int, int, int, int, str]:\n"
            "    parts = text.strip().split('.')\n"
            "    if len(parts) != 3:\n"
            "        raise ValueError(f'Invalid version: {text}')\n"
            "    return (int(parts[0]), int(parts[1]), int(parts[2]), 1, '')\n\n"
            "def compare_semver(left: str, right: str) -> int:\n"
            "    if left < right:\n"
            "        return -1\n"
            "    if left > right:\n"
            "        return 1\n"
            "    return 0\n"
        ),
        "solution": (
            "def parse_semver(text: str) -> tuple[int, int, int, int, str]:\n"
            "    cleaned = text.strip()\n"
            "    core, sep, pre = cleaned.partition('-')\n"
            "    parts = core.split('.')\n"
            "    if len(parts) != 3 or any(not p.isdigit() for p in parts):\n"
            "        raise ValueError(f'Invalid version: {text}')\n"
            "    is_release = 0 if sep else 1\n"
            "    return (int(parts[0]), int(parts[1]), int(parts[2]), is_release, pre)\n\n"
            "def compare_semver(left: str, right: str) -> int:\n"
            "    a, b = parse_semver(left), parse_semver(right)\n"
            "    return -1 if a < b else 1 if a > b else 0\n"
        ),
        "test_name": "test_semver.py",
        "test": (
            "import unittest\n"
            "from semver import compare_semver\n\n"
            "class TestSemver(unittest.TestCase):\n"
            "    def test_numeric_and_prerelease(self):\n"
            "        self.assertEqual(compare_semver('1.10.0', '1.2.0'), 1)\n"
            "        self.assertEqual(compare_semver('1.0.0-alpha', '1.0.0'), -1)\n"
            "        self.assertEqual(compare_semver('2.0.0', '2.0.0'), 0)\n"
            "        self.assertEqual(compare_semver('1.0.0-alpha', '1.0.0-beta'), -1)\n"
            "    def test_invalid_raises(self):\n"
            "        with self.assertRaises(ValueError):\n"
            "            compare_semver('1.2', '1.2.0')\n"
        ),
        "check": [sys.executable, "-m", "unittest", "-v"],
        "objective": (
            "Fix parse_semver and compare_semver in semver.py so versions compare numerically "
            "(1.10.0 > 1.2.0) and prerelease tags (e.g. 1.0.0-alpha) sort before final releases (1.0.0)."
        ),
    },
    {
        "name": "systems-rate-limiter",
        "category": "systems",
        "source": "limiter.py",
        "broken": (
            "from collections import deque\n\n"
            "class SlidingWindowLimiter:\n"
            "    def __init__(self, limit: int, window_seconds: float) -> None:\n"
            "        self.limit = limit\n"
            "        self.window = window_seconds\n"
            "        self._events: deque[float] = deque()\n\n"
            "    def allow(self, now: float) -> bool:\n"
            "        while self._events and now - self._events[0] > self.window:\n"
            "            self._events.popleft()\n"
            "        if len(self._events) > self.limit:\n"
            "            return False\n"
            "        self._events.append(now)\n"
            "        return True\n"
        ),
        "solution": (
            "from collections import deque\n\n"
            "class SlidingWindowLimiter:\n"
            "    def __init__(self, limit: int, window_seconds: float) -> None:\n"
            "        self.limit = limit\n"
            "        self.window = window_seconds\n"
            "        self._events: deque[float] = deque()\n\n"
            "    def allow(self, now: float) -> bool:\n"
            "        cutoff = now - self.window\n"
            "        while self._events and self._events[0] <= cutoff:\n"
            "            self._events.popleft()\n"
            "        if len(self._events) >= self.limit:\n"
            "            return False\n"
            "        self._events.append(now)\n"
            "        return True\n"
        ),
        "test_name": "test_limiter.py",
        "test": (
            "import unittest\n"
            "from limiter import SlidingWindowLimiter\n\n"
            "class TestLimiter(unittest.TestCase):\n"
            "    def test_exact_limit_and_window_boundary(self):\n"
            "        lim = SlidingWindowLimiter(limit=2, window_seconds=10.0)\n"
            "        self.assertTrue(lim.allow(0.0))\n"
            "        self.assertTrue(lim.allow(5.0))\n"
            "        self.assertFalse(lim.allow(9.9))\n"
            "        self.assertTrue(lim.allow(10.0))\n"
            "        self.assertFalse(lim.allow(14.9))\n"
            "        self.assertTrue(lim.allow(15.0))\n"
        ),
        "check": [sys.executable, "-m", "unittest", "-v"],
        "objective": (
            "Fix SlidingWindowLimiter.allow in limiter.py so at most `limit` events are permitted "
            "within any half-open window (now - window, now], expiring events at or before now - window."
        ),
    },
    {
        "name": "security-path-guard",
        "category": "security",
        "source": "guard.py",
        "broken": (
            "from pathlib import Path\n\n"
            "def resolve_under_root(root: Path, user_path: str) -> Path:\n"
            "    base = root.resolve()\n"
            "    candidate = (base / user_path).resolve()\n"
            "    if not str(candidate).startswith(str(base)):\n"
            "        raise ValueError('Path escapes root')\n"
            "    return candidate\n"
        ),
        "solution": (
            "from pathlib import Path\n\n"
            "def resolve_under_root(root: Path, user_path: str) -> Path:\n"
            "    if '\\x00' in user_path:\n"
            "        raise ValueError('Invalid null byte in path')\n"
            "    base = root.resolve()\n"
            "    candidate = (base / user_path).resolve()\n"
            "    if not candidate.is_relative_to(base):\n"
            "        raise ValueError('Path escapes root')\n"
            "    return candidate\n"
        ),
        "test_name": "test_guard.py",
        "test": (
            "from pathlib import Path\n"
            "import tempfile\n"
            "import unittest\n"
            "from guard import resolve_under_root\n\n"
            "class TestGuard(unittest.TestCase):\n"
            "    def test_blocks_sibling_prefix_bypass_and_traversal(self):\n"
            "        with tempfile.TemporaryDirectory() as tmp:\n"
            "            root = Path(tmp) / 'app'\n"
            "            sibling = Path(tmp) / 'app_secret'\n"
            "            root.mkdir()\n"
            "            sibling.mkdir()\n"
            "            self.assertEqual(resolve_under_root(root, '.'), root.resolve())\n"
            "            self.assertEqual(resolve_under_root(root, 'sub/file.txt'), (root / 'sub/file.txt').resolve())\n"
            "            with self.assertRaises(ValueError):\n"
            "                resolve_under_root(root, '../app_secret/key.txt')\n"
            "            with self.assertRaises(ValueError):\n"
            "                resolve_under_root(root, '/etc/passwd')\n"
            "            with self.assertRaises(ValueError):\n"
            "                resolve_under_root(root, 'safe\\x00.txt')\n"
        ),
        "check": [sys.executable, "-m", "unittest", "-v"],
        "objective": (
            "Fix resolve_under_root in guard.py to prevent sibling-directory prefix bypasses "
            "(e.g. ../app_secret when root is .../app) using Path.is_relative_to and reject NUL bytes."
        ),
    },
    {
        "name": "multihunk-normalizer",
        "category": "multi-hunk",
        "source": "normalize.py",
        "broken": (
            "import re\n\n"
            "def collapse_spaces(text: str) -> str:\n"
            "    return text.replace('  ', ' ')\n\n"
            "def slugify(text: str) -> str:\n"
            "    return text.lower().replace(' ', '-')\n"
        ),
        "solution": (
            "import re\n\n"
            "def collapse_spaces(text: str) -> str:\n"
            "    return re.sub(r'\\s+', ' ', text.strip())\n\n"
            "def slugify(text: str) -> str:\n"
            "    cleaned = re.sub(r'[^a-z0-9]+', '-', text.lower()).strip('-')\n"
            "    return cleaned\n"
        ),
        "test_name": "test_normalize.py",
        "test": (
            "import unittest\n"
            "from normalize import collapse_spaces, slugify\n\n"
            "class TestNormalize(unittest.TestCase):\n"
            "    def test_collapse_and_slugify(self):\n"
            "        self.assertEqual(collapse_spaces('  alpha\\t\\t beta   gamma  '), 'alpha beta gamma')\n"
            "        self.assertEqual(slugify('  Hello,   World! 2026  '), 'hello-world-2026')\n"
            "        self.assertEqual(slugify('---'), '')\n"
        ),
        "check": [sys.executable, "-m", "unittest", "-v"],
        "objective": (
            "Fix collapse_spaces and slugify in normalize.py: collapse_spaces must trim and collapse "
            "all runs of whitespace to one space; slugify must lowercase, replace non-alphanumeric runs "
            "with single hyphens, and strip leading/trailing hyphens."
        ),
    },
]

# Keep legacy alias for backwards compatibility.
FIXTURES = SUITE

MOCK_MODELS: tuple[str, ...] = (
    "mock-frontier-9b:q8_0",
    "mock-coder-7b:q4_K_M",
    "mock-fast-1.5b:q4_0",
)


def _make_mock_harness(
    model_tag: str,
    fixture: Mapping[str, Any],
) -> tuple[Callable[[], dict[str, dict[str, Any]]], Callable[..., models.GenerationResult]]:
    """Create realistic deterministic mock model behaviors exercising real Git + isolated checks + repair."""
    name = str(fixture["name"])
    source = str(fixture["source"])
    solution = str(fixture["solution"])
    broken = str(fixture["broken"])
    call_count = 0

    def loader() -> dict[str, dict[str, Any]]:
        digests = {
            "mock-frontier-9b:q8_0": "sha256:mock9b0000000000000000000000000000000000000000000000000000000001",
            "mock-coder-7b:q4_K_M": "sha256:mock7b0000000000000000000000000000000000000000000000000000000002",
            "mock-fast-1.5b:q4_0": "sha256:mock1b0000000000000000000000000000000000000000000000000000000003",
        }
        return {
            model_tag: {
                "name": model_tag,
                "size": 4_000_000_000,
                "digest": digests.get(model_tag, "sha256:mock000000000000000000000000000000000000000000000000000000000000"),
            }
        }

    def generator(model: str, system: str, payload: Mapping[str, Any]) -> models.GenerationResult:
        nonlocal call_count
        call_count += 1
        is_repair = "check_failures" in payload

        # Simulate realistic model-tier token throughput (tok/s) and repair profiles.
        if model_tag == "mock-frontier-9b:q8_0":
            eval_tokens, eval_ns = 110, 2_500_000_000  # 44.0 tok/s
            # Solves 6/7 first try; needs 1 self-healing repair on systems-rate-limiter -> 7/7 pass@1.
            if name == "systems-rate-limiter" and not is_repair:
                partial = broken.replace("len(self._events) > self.limit", "len(self._events) >= self.limit")
                data = {"summary": "Fix strict limit check", "changes": [{"path": source, "content": partial}]}
            else:
                data = {"summary": f"Fix {name}", "changes": [{"path": source, "content": solution}]}
        elif model_tag == "mock-coder-7b:q4_K_M":
            eval_tokens, eval_ns = 130, 2_000_000_000  # 65.0 tok/s
            # Solves 4/7 first try, recovers 2 via self-healing repair (6/7 pass@1), fails security-path-guard.
            if name == "security-path-guard":
                weak = broken.replace("startswith(str(base))", "startswith(str(base) + '/')")
                data = {"summary": "Add slash suffix", "changes": [{"path": source, "content": weak}]}
            elif name in {"algo-lru-cache", "parsing-semver"} and not is_repair:
                # Deliberate partial first attempt recovered on repair iteration 1.
                partial = broken + "\n# first attempt incomplete\n"
                data = {"summary": "Partial attempt", "changes": [{"path": source, "content": partial}]}
            else:
                data = {"summary": f"Fix {name}", "changes": [{"path": source, "content": solution}]}
        else:
            eval_tokens, eval_ns = 145, 1_250_000_000  # 116.0 tok/s
            # Fast small model: solves 3/7 (1 after repair), fails 4/7 (including 1 schema retry).
            if name in {"bugfix-pricing", "algo-lower-bound"}:
                data = {"summary": f"Fix {name}", "changes": [{"path": source, "content": solution}]}
            elif name == "multihunk-normalizer":
                if call_count == 1 and "retry_feedback" not in payload:
                    # Trigger Stage A parse/anchor retry on first try.
                    data = {"summary": "Bad anchor", "changes": [{"path": source, "old": "MISSING_LINE", "new": "x"}]}
                else:
                    data = {"summary": f"Fix {name}", "changes": [{"path": source, "content": solution}]}
            else:
                wrong = broken + "\n# unresolved attempt\n"
                data = {"summary": "Attempted fix", "changes": [{"path": source, "content": wrong}]}

        return models.GenerationResult(
            data=data,
            model=model,
            prompt_eval_count=320,
            eval_count=eval_tokens,
            eval_duration_ns=eval_ns,
            total_duration_ns=eval_ns + 250_000_000,
        )

    return loader, generator


def trial(
    fixture: Mapping[str, Any],
    requested: str,
    *,
    backend: str = checks.LOCAL_BACKEND,
    max_repairs: int = worker.DEFAULT_MAX_REPAIRS,
    temperature: float = models.DEFAULT_TEMPERATURE,
    seed: int | None = models.DEFAULT_SEED,
    mock: bool = False,
    timeout: float | None = 30.0,
) -> dict[str, Any]:
    with TemporaryDirectory(prefix="engineer-eval-") as temp:
        root = Path(temp)
        project = root / "project"
        subprocess.run(["git", "init", "-q", str(project)], check=True, timeout=30)
        repo.git(project, "config", "core.autocrlf", "false")
        (project / str(fixture["source"])).write_text(str(fixture["broken"]), encoding="utf-8")
        (project / str(fixture["test_name"])).write_text(str(fixture["test"]), encoding="utf-8")
        repo.git(project, "add", ".")
        repo.git(
            project,
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-qm",
            "Benchmark fixture",
        )
        store = Store(root / "state")
        check_cmd = [str(part) for part in fixture["check"]]
        if check_cmd and check_cmd[0] == "python3":
            check_cmd[0] = sys.executable
        store.register("fixture", project, [check_cmd], backend)
        task_id = store.enqueue(
            "fixture",
            repo.revision(project),
            str(fixture["objective"]),
            "edit",
            requested,
            0,
            None,
            [str(fixture["source"]), str(fixture["test_name"])],
        )
        if mock:
            loader, generator = _make_mock_harness(requested, fixture)
            result = worker.run(
                store,
                task_id,
                loader=loader,
                generator=generator,
                max_repairs=max_repairs,
                temperature=temperature,
                seed=seed,
                check_timeout=timeout,
            )
        else:
            result = worker.run(
                store,
                task_id,
                max_repairs=max_repairs,
                temperature=temperature,
                seed=seed,
                check_timeout=timeout,
            )
        result = result or {"status": "blocked"}
        verification = result.get("verification", {})
        baseline = verification.get("baseline", [])
        candidate = verification.get("checks", [])
        passed = (
            result["status"] == "verified"
            and bool(baseline)
            and baseline[0].get("exit") != 0
            and result.get("files") == [fixture["source"]]
        )
        repair_iterations = int(result.get("repair_iterations") or 0)
        schema_attempts = int(result.get("schema_attempts") or 0)
        telemetry = result.get("telemetry") or {}
        row: dict[str, Any] = {
            "fixture": str(fixture["name"]),
            "category": str(fixture.get("category", "general")),
            "model": requested,
            "model_digest": result.get("model_digest"),
            "passed": bool(passed),
            "passed_first_try": bool(passed and repair_iterations == 0),
            "patch_applied": bool(result.get("patch_apply_ok")),
            "schema_first_try": schema_attempts == 1,
            "repair_iterations": repair_iterations,
            "status": result["status"],
            "seconds": result.get("seconds"),
            "tokens_per_sec": telemetry.get("tokens_per_sec"),
            "eval_tokens": telemetry.get("eval_count"),
            "baseline_exit": baseline[0].get("exit") if baseline else None,
            "candidate_exit": candidate[0].get("exit") if candidate else None,
        }
        if not passed:
            row["detail"] = (
                result.get("error")
                or verification.get("reason")
                or (candidate[0]["output"][-1000:] if candidate else result.get("summary"))
            )
        return row


def summarize_model(model_tag: str, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    if total == 0:
        return {
            "model": model_tag,
            "tasks": 0,
            "passed": 0,
            "pass_at_1": 0.0,
            "first_try_pass_rate": 0.0,
            "repair_gain": 0.0,
            "patch_apply_rate": 0.0,
            "schema_compliance_rate": 0.0,
            "avg_repair_iterations": 0.0,
            "avg_tokens_per_sec": None,
            "median_seconds": 0.0,
        }
    passed = sum(1 for r in rows if r["passed"])
    first_try = sum(1 for r in rows if r.get("passed_first_try"))
    applied = sum(1 for r in rows if r.get("patch_applied"))
    schema_ok = sum(1 for r in rows if r.get("schema_first_try"))
    repairs = [int(r.get("repair_iterations") or 0) for r in rows]
    tok_rates = [float(r["tokens_per_sec"]) for r in rows if isinstance(r.get("tokens_per_sec"), (int, float))]
    latencies = [float(r["seconds"]) for r in rows if isinstance(r.get("seconds"), (int, float))]
    pass_at_1 = round(passed / total, 4)
    first_try_rate = round(first_try / total, 4)
    return {
        "model": model_tag,
        "model_digest": next((r.get("model_digest") for r in rows if r.get("model_digest")), None),
        "tasks": total,
        "passed": passed,
        "pass_at_1": pass_at_1,
        "first_try_pass_rate": first_try_rate,
        "repair_gain": round(pass_at_1 - first_try_rate, 4),
        "patch_apply_rate": round(applied / total, 4),
        "schema_compliance_rate": round(schema_ok / total, 4),
        "avg_repair_iterations": round(sum(repairs) / total, 2),
        "avg_tokens_per_sec": round(sum(tok_rates) / len(tok_rates), 1) if tok_rates else None,
        "median_seconds": round(statistics.median(latencies), 2) if latencies else 0.0,
    }


def run_benchmark(
    model_tags: Sequence[str],
    *,
    fixtures: Sequence[Mapping[str, Any]] | None = None,
    backend: str = checks.LOCAL_BACKEND,
    max_repairs: int = worker.DEFAULT_MAX_REPAIRS,
    temperature: float = models.DEFAULT_TEMPERATURE,
    seed: int | None = models.DEFAULT_SEED,
    mock: bool = False,
    timeout: float | None = 30.0,
) -> dict[str, Any]:
    selected_fixtures = list(fixtures) if fixtures is not None else list(SUITE)
    tags = list(model_tags) if model_tags else (list(MOCK_MODELS) if mock else [])
    if not tags:
        raise ValueError("Provide at least one model tag or pass --mock")

    trials: list[dict[str, Any]] = []
    leaderboard: list[dict[str, Any]] = []
    for tag in tags:
        model_rows = [
            trial(
                fixture,
                tag,
                backend=backend,
                max_repairs=max_repairs,
                temperature=temperature,
                seed=seed,
                mock=mock,
                timeout=timeout,
            )
            for fixture in selected_fixtures
        ]
        trials.extend(model_rows)
        leaderboard.append(summarize_model(tag, model_rows))

    leaderboard.sort(
        key=lambda row: (
            -float(row["pass_at_1"]),
            -float(row["patch_apply_rate"]),
            -(float(row["avg_tokens_per_sec"]) if row["avg_tokens_per_sec"] is not None else -1.0),
            str(row["model"]),
        )
    )
    return {
        "suite_version": SUITE_VERSION,
        "mode": "mock" if mock else "live",
        "created_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "config": {
            "backend": backend,
            "temperature": temperature,
            "seed": seed,
            "max_repairs": max_repairs,
            "tasks": [str(f["name"]) for f in selected_fixtures],
        },
        "environment": {
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "git_version": repo.git_version(),
        },
        "leaderboard": leaderboard,
        "trials": trials,
    }


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def render_markdown(report: Mapping[str, Any]) -> str:
    cfg = report.get("config", {})
    mode = str(report.get("mode", "live"))
    header_note = (
        "Deterministic mock model profiles running through the real Git, patch, and isolated unittest pipeline."
        if mode == "mock"
        else "Live local Ollama inference running through the isolated Git snapshot and check pipeline."
    )
    lines = [
        f"# Local Engineer Evaluation Leaderboard (`suite v{report.get('suite_version', SUITE_VERSION)}`)",
        "",
        f"> {header_note}",
        "",
        f"- **Mode:** `{mode}` | **Backend:** `{cfg.get('backend')}` | "
        f"**Temperature:** `{cfg.get('temperature')}` | **Seed:** `{cfg.get('seed')}` | "
        f"**Max Repairs:** `{cfg.get('max_repairs')}`",
        "",
        "| Rank | Model | pass@1 | 1st-Try | Repair Gain | Patch Apply | Schema 1st-Try | Avg Repairs | Throughput (tok/s) | Median Latency |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rank, row in enumerate(report.get("leaderboard", []), start=1):
        tok_str = f"{row['avg_tokens_per_sec']:.1f}" if row.get("avg_tokens_per_sec") is not None else "n/a"
        gain_str = f"+{_pct(row['repair_gain'])}" if row["repair_gain"] > 0 else _pct(row["repair_gain"])
        lines.append(
            f"| {rank} | `{row['model']}` | **{_pct(row['pass_at_1'])}** ({row['passed']}/{row['tasks']}) "
            f"| {_pct(row['first_try_pass_rate'])} | {gain_str} | {_pct(row['patch_apply_rate'])} "
            f"| {_pct(row['schema_compliance_rate'])} | {row['avg_repair_iterations']:.2f} "
            f"| {tok_str} | {row['median_seconds']:.2f}s |"
        )

    tasks = list(cfg.get("tasks", []))
    trials = list(report.get("trials", []))
    if tasks and trials:
        lookup = {(t["model"], t["fixture"]): t for t in trials}
        lines.extend(["", "## Per-Task Matrix", ""])
        lines.append("| Model | " + " | ".join(tasks) + " |")
        lines.append("|---|" + "|".join(":---:" for _ in tasks) + "|")
        for row in report.get("leaderboard", []):
            model_name = row["model"]
            cells: list[str] = []
            for task_name in tasks:
                item = lookup.get((model_name, task_name))
                if not item:
                    cells.append("-")
                elif item["passed"]:
                    rep = int(item.get("repair_iterations") or 0)
                    cells.append("PASS" if rep == 0 else f"PASS (+{rep}r)")
                else:
                    cells.append("FAIL")
            lines.append(f"| `{model_name}` | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def resolve_backend(choice: str) -> str:
    if choice == "local":
        return checks.LOCAL_BACKEND
    if choice == "macos":
        if sys.platform != "darwin":
            raise ValueError("The macos check backend requires macOS")
        return macos.BACKEND
    return choice


def heldout_fingerprints() -> list[Any]:
    """Build deterministic leakage-guard fingerprints for all held-out evaluation tasks."""
    from . import dataset

    fps = []
    for item in SUITE:
        if item.get("split", "heldout-test") != "heldout-test":
            continue
        sources: dict[str, str] = {}
        src_name = str(item.get("source", ""))
        if src_name:
            if isinstance(item.get("broken"), str):
                sources[src_name] = item["broken"]
            if isinstance(item.get("solution"), str):
                sources[f"solution/{src_name}"] = item["solution"]
        fps.append(
            dataset.build_heldout_fingerprint(
                str(item["name"]),
                str(item.get("objective", "")),
                sources,
            )
        )
    return fps
