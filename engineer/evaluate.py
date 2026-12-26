"""MLE-grade stratified coding evaluation harness, inference profiler, and ablation reporter."""

from __future__ import annotations

import math
import platform
import statistics
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from . import checks, dataset, macos, models, repo, worker
from .store import Store

SUITE_VERSION = "3.0"
CATEGORIES: tuple[str, ...] = (
    "bugfix",
    "algorithms",
    "systems-concurrency",
    "multi-hunk-refactor",
)
SPLITS: tuple[str, ...] = ("dev", "heldout-test")

# 20 stratified Python coding tasks: 4 categories x 5 tasks (8 dev + 12 heldout-test).
SUITE: list[dict[str, Any]] = [
    # --- Category 1: bugfix (2 dev, 3 heldout-test) ---
    {
        "name": "bugfix-pricing",
        "category": "bugfix",
        "split": "dev",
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
        "name": "bugfix-iso-duration",
        "category": "bugfix",
        "split": "dev",
        "source": "iso_dur.py",
        "broken": (
            "import re\n\n"
            "def parse_iso_duration(expr: str) -> int:\n"
            "    m = re.fullmatch(r'PT(?:(\\d+)H)?(?:(\\d+)M)?(?:(\\d+)S)?', expr)\n"
            "    if not m:\n"
            "        raise ValueError(f'Invalid duration: {expr}')\n"
            "    h, mins, s = (int(g or 0) for g in m.groups())\n"
            "    return h * 60 + mins * 60 + s\n"
        ),
        "solution": (
            "import re\n\n"
            "def parse_iso_duration(expr: str) -> int:\n"
            "    m = re.fullmatch(r'PT(?:(\\d+)H)?(?:(\\d+)M)?(?:(\\d+)S)?', expr)\n"
            "    if not m or not any(m.groups()):\n"
            "        raise ValueError(f'Invalid duration: {expr}')\n"
            "    h, mins, s = (int(g or 0) for g in m.groups())\n"
            "    return h * 3600 + mins * 60 + s\n"
        ),
        "test_name": "test_iso_dur.py",
        "test": (
            "import unittest\nfrom iso_dur import parse_iso_duration\n"
            "class TestIsoDur(unittest.TestCase):\n"
            "    def test_valid(self):\n"
            "        self.assertEqual(parse_iso_duration('PT1H30M15S'), 5415)\n"
            "        self.assertEqual(parse_iso_duration('PT45S'), 45)\n"
            "    def test_empty_pt_rejected(self):\n"
            "        with self.assertRaises(ValueError):\n            parse_iso_duration('PT')\n"
        ),
        "check": [sys.executable, "-m", "unittest", "-v"],
        "objective": "Fix parse_iso_duration in iso_dur.py so hours convert via 3600 seconds and bare 'PT' raises ValueError.",
    },
    {
        "name": "bugfix-csv-quoting",
        "category": "bugfix",
        "split": "heldout-test",
        "source": "csv_row.py",
        "broken": (
            "def format_csv_row(fields: list[str]) -> str:\n"
            "    return ','.join(fields)\n"
        ),
        "solution": (
            "def format_csv_row(fields: list[str]) -> str:\n"
            "    encoded: list[str] = []\n"
            "    for field in fields:\n"
            "        if any(ch in field for ch in (',', '\"', '\\n', '\\r')):\n"
            "            encoded.append('\"' + field.replace('\"', '\"\"') + '\"')\n"
            "        else:\n"
            "            encoded.append(field)\n"
            "    return ','.join(encoded)\n"
        ),
        "test_name": "test_csv_row.py",
        "test": (
            "import unittest\nfrom csv_row import format_csv_row\n"
            "class TestCsvRow(unittest.TestCase):\n"
            "    def test_rfc4180(self):\n"
            "        self.assertEqual(format_csv_row(['a', 'b,c', 'say \"hi\"']), 'a,\"b,c\",\"say \"\"hi\"\"\"')\n"
            "        self.assertEqual(format_csv_row(['line1\\nline2', 'ok']), '\"line1\\nline2\",ok')\n"
        ),
        "check": [sys.executable, "-m", "unittest", "-v"],
        "objective": "Fix format_csv_row in csv_row.py to apply RFC 4180 quoting and double-quote escaping for commas, quotes, or newlines.",
    },
    {
        "name": "bugfix-ini-merge",
        "category": "bugfix",
        "split": "heldout-test",
        "source": "ini_merge.py",
        "broken": (
            "def merge_sections(base: dict[str, dict[str, str]], override: dict[str, dict[str, str]]) -> dict[str, dict[str, str]]:\n"
            "    merged = dict(base)\n"
            "    merged.update(override)\n"
            "    return merged\n"
        ),
        "solution": (
            "def merge_sections(base: dict[str, dict[str, str]], override: dict[str, dict[str, str]]) -> dict[str, dict[str, str]]:\n"
            "    merged: dict[str, dict[str, str]] = {sec: dict(vals) for sec, vals in base.items()}\n"
            "    for sec, vals in override.items():\n"
            "        merged.setdefault(sec, {}).update(vals)\n"
            "    return merged\n"
        ),
        "test_name": "test_ini_merge.py",
        "test": (
            "import unittest\nfrom ini_merge import merge_sections\n"
            "class TestIniMerge(unittest.TestCase):\n"
            "    def test_deep_section_merge_and_no_mutation(self):\n"
            "        base = {'db': {'host': 'localhost', 'port': '5432'}}\n"
            "        override = {'db': {'port': '6432'}, 'cache': {'ttl': '60'}}\n"
            "        out = merge_sections(base, override)\n"
            "        self.assertEqual(out, {'db': {'host': 'localhost', 'port': '6432'}, 'cache': {'ttl': '60'}})\n"
            "        self.assertEqual(base['db']['port'], '5432')\n"
        ),
        "check": [sys.executable, "-m", "unittest", "-v"],
        "objective": "Fix merge_sections in ini_merge.py to deep-merge per-section keys without mutating base.",
    },
    {
        "name": "bugfix-retry-jitter",
        "category": "bugfix",
        "split": "heldout-test",
        "source": "jitter.py",
        "broken": (
            "def jittered_wait(base_seconds: float, jitter_ratio: float, sample: float) -> float:\n"
            "    return base_seconds + sample * jitter_ratio\n"
        ),
        "solution": (
            "def jittered_wait(base_seconds: float, jitter_ratio: float, sample: float) -> float:\n"
            "    if base_seconds < 0 or not 0.0 <= jitter_ratio <= 1.0 or not 0.0 <= sample <= 1.0:\n"
            "        raise ValueError('invalid jitter arguments')\n"
            "    low = base_seconds * (1.0 - jitter_ratio)\n"
            "    high = base_seconds * (1.0 + jitter_ratio)\n"
            "    return round(low + sample * (high - low), 6)\n"
        ),
        "test_name": "test_jitter.py",
        "test": (
            "import unittest\nfrom jitter import jittered_wait\n"
            "class TestJitter(unittest.TestCase):\n"
            "    def test_symmetric_bounds(self):\n"
            "        self.assertEqual(jittered_wait(10.0, 0.2, 0.0), 8.0)\n"
            "        self.assertEqual(jittered_wait(10.0, 0.2, 0.5), 10.0)\n"
            "        self.assertEqual(jittered_wait(10.0, 0.2, 1.0), 12.0)\n"
            "        with self.assertRaises(ValueError):\n            jittered_wait(10.0, 1.5, 0.5)\n"
        ),
        "check": [sys.executable, "-m", "unittest", "-v"],
        "objective": "Fix jittered_wait in jitter.py to interpolate sample in [0,1] across [base*(1-r), base*(1+r)] and validate inputs.",
    },
    # --- Category 2: algorithms (2 dev, 3 heldout-test) ---
    {
        "name": "algo-lower-bound",
        "category": "algorithms",
        "split": "dev",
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
        "name": "algo-topo-sort",
        "category": "algorithms",
        "split": "dev",
        "source": "topo.py",
        "broken": (
            "def topo_sort(deps: dict[str, list[str]]) -> list[str]:\n"
            "    return sorted(deps)\n"
        ),
        "solution": (
            "import heapq\n\n"
            "def topo_sort(deps: dict[str, list[str]]) -> list[str]:\n"
            "    nodes = set(deps)\n"
            "    for prereqs in deps.values():\n"
            "        nodes.update(prereqs)\n"
            "    indeg = {n: 0 for n in nodes}\n"
            "    adj: dict[str, list[str]] = {n: [] for n in nodes}\n"
            "    for node, prereqs in deps.items():\n"
            "        for p in set(prereqs):\n"
            "            adj[p].append(node)\n"
            "            indeg[node] += 1\n"
            "    ready = [n for n, deg in indeg.items() if deg == 0]\n"
            "    heapq.heapify(ready)\n"
            "    order: list[str] = []\n"
            "    while ready:\n"
            "        cur = heapq.heappop(ready)\n"
            "        order.append(cur)\n"
            "        for nxt in adj[cur]:\n"
            "            indeg[nxt] -= 1\n"
            "            if indeg[nxt] == 0:\n"
            "                heapq.heappush(ready, nxt)\n"
            "    if len(order) != len(nodes):\n"
            "        raise ValueError('Cycle detected in dependency graph')\n"
            "    return order\n"
        ),
        "test_name": "test_topo.py",
        "test": (
            "import unittest\nfrom topo import topo_sort\n"
            "class TestTopo(unittest.TestCase):\n"
            "    def test_order_and_cycle(self):\n"
            "        self.assertEqual(topo_sort({'deploy': ['build', 'test'], 'test': ['build'], 'build': []}), ['build', 'test', 'deploy'])\n"
            "        with self.assertRaises(ValueError):\n            topo_sort({'a': ['b'], 'b': ['a']})\n"
        ),
        "check": [sys.executable, "-m", "unittest", "-v"],
        "objective": "Fix topo_sort in topo.py using Kahn's algorithm with lexicographic tie-breaking and raise ValueError on cycles.",
    },
    {
        "name": "algo-lru-cache",
        "category": "algorithms",
        "split": "heldout-test",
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
        "name": "algo-interval-merge",
        "category": "algorithms",
        "split": "heldout-test",
        "source": "intervals.py",
        "broken": (
            "def merge_intervals(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
            "    if not spans:\n        return []\n"
            "    ordered = sorted(spans)\n"
            "    out = [ordered[0]]\n"
            "    for s, e in ordered[1:]:\n"
            "        ps, pe = out[-1]\n"
            "        if s < pe:\n            out[-1] = (ps, e)\n"
            "        else:\n            out.append((s, e))\n"
            "    return out\n"
        ),
        "solution": (
            "def merge_intervals(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
            "    if not spans:\n        return []\n"
            "    ordered = sorted(spans)\n"
            "    out = [ordered[0]]\n"
            "    for s, e in ordered[1:]:\n"
            "        ps, pe = out[-1]\n"
            "        if s <= pe:\n            out[-1] = (ps, max(pe, e))\n"
            "        else:\n            out.append((s, e))\n"
            "    return out\n"
        ),
        "test_name": "test_intervals.py",
        "test": (
            "import unittest\nfrom intervals import merge_intervals\n"
            "class TestIntervals(unittest.TestCase):\n"
            "    def test_nested_and_touching(self):\n"
            "        self.assertEqual(merge_intervals([(1, 10), (2, 5), (10, 12), (15, 18)]), [(1, 12), (15, 18)])\n"
            "        self.assertEqual(merge_intervals([]), [])\n"
        ),
        "check": [sys.executable, "-m", "unittest", "-v"],
        "objective": "Fix merge_intervals in intervals.py so touching intervals (s == pe) merge and contained spans preserve max(pe, e).",
    },
    {
        "name": "algo-edit-distance",
        "category": "algorithms",
        "split": "heldout-test",
        "source": "levenshtein.py",
        "broken": (
            "def edit_distance(a: str, b: str) -> int:\n"
            "    return abs(len(a) - len(b)) + sum(1 for x, y in zip(a, b) if x != y)\n"
        ),
        "solution": (
            "def edit_distance(a: str, b: str) -> int:\n"
            "    prev = list(range(len(b) + 1))\n"
            "    for i, ca in enumerate(a, start=1):\n"
            "        cur = [i] + [0] * len(b)\n"
            "        for j, cb in enumerate(b, start=1):\n"
            "            cost = 0 if ca == cb else 1\n"
            "            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)\n"
            "        prev = cur\n"
            "    return prev[-1]\n"
        ),
        "test_name": "test_levenshtein.py",
        "test": (
            "import unittest\nfrom levenshtein import edit_distance\n"
            "class TestEditDistance(unittest.TestCase):\n"
            "    def test_dp(self):\n"
            "        self.assertEqual(edit_distance('kitten', 'sitting'), 3)\n"
            "        self.assertEqual(edit_distance('sunday', 'saturday'), 3)\n"
            "        self.assertEqual(edit_distance('abc', 'b'), 2)\n"
            "        self.assertEqual(edit_distance('', 'abc'), 3)\n"
        ),
        "check": [sys.executable, "-m", "unittest", "-v"],
        "objective": "Fix edit_distance in levenshtein.py using dynamic programming for true Levenshtein insert/delete/replace cost.",
    },
    # --- Category 3: systems-concurrency (2 dev, 3 heldout-test) ---
    {
        "name": "systems-rate-limiter",
        "category": "systems-concurrency",
        "split": "dev",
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
        "name": "systems-token-bucket",
        "category": "systems-concurrency",
        "split": "dev",
        "source": "token_bucket.py",
        "broken": (
            "import threading\n\n"
            "class TokenBucket:\n"
            "    def __init__(self, capacity: float, refill_rate: float, now: float = 0.0) -> None:\n"
            "        self.capacity = capacity\n        self.refill_rate = refill_rate\n"
            "        self._tokens = capacity\n        self._last = now\n"
            "    def take(self, cost: float, now: float) -> bool:\n"
            "        self._tokens += (now - self._last) * self.refill_rate\n"
            "        self._last = now\n"
            "        if self._tokens >= cost:\n            self._tokens -= cost\n            return True\n"
            "        return False\n"
        ),
        "solution": (
            "import threading\n\n"
            "class TokenBucket:\n"
            "    def __init__(self, capacity: float, refill_rate: float, now: float = 0.0) -> None:\n"
            "        self.capacity = capacity\n        self.refill_rate = refill_rate\n"
            "        self._tokens = capacity\n        self._last = now\n"
            "        self._lock = threading.Lock()\n"
            "    def take(self, cost: float, now: float) -> bool:\n"
            "        with self._lock:\n"
            "            if now > self._last:\n"
            "                self._tokens = min(self.capacity, self._tokens + (now - self._last) * self.refill_rate)\n"
            "                self._last = now\n"
            "            if self._tokens >= cost:\n"
            "                self._tokens -= cost\n"
            "                return True\n"
            "            return False\n"
        ),
        "test_name": "test_token_bucket.py",
        "test": (
            "import unittest\nfrom token_bucket import TokenBucket\n"
            "class TestBucket(unittest.TestCase):\n"
            "    def test_cap_and_monotonic(self):\n"
            "        tb = TokenBucket(capacity=5.0, refill_rate=1.0, now=0.0)\n"
            "        self.assertTrue(tb.take(5.0, 100.0))\n"
            "        self.assertFalse(tb.take(1.0, 100.0))\n"
            "        self.assertTrue(tb.take(2.0, 102.0))\n"
            "        self.assertFalse(tb.take(1.0, 90.0))\n"
        ),
        "check": [sys.executable, "-m", "unittest", "-v"],
        "objective": "Fix TokenBucket in token_bucket.py to cap refilled tokens at capacity, guard backward timestamps, and synchronize with a Lock.",
    },
    {
        "name": "systems-ring-buffer",
        "category": "systems-concurrency",
        "split": "heldout-test",
        "source": "ring_buf.py",
        "broken": (
            "class RingBuffer:\n"
            "    def __init__(self, capacity: int) -> None:\n"
            "        self.capacity = capacity\n        self._buf: list[int] = []\n"
            "    def push(self, val: int) -> None:\n"
            "        if len(self._buf) < self.capacity:\n            self._buf.append(val)\n"
            "    def items(self) -> list[int]:\n        return list(self._buf)\n"
        ),
        "solution": (
            "from collections import deque\n\n"
            "class RingBuffer:\n"
            "    def __init__(self, capacity: int) -> None:\n"
            "        if capacity <= 0:\n            raise ValueError('capacity must be positive')\n"
            "        self.capacity = capacity\n        self._buf: deque[int] = deque(maxlen=capacity)\n"
            "    def push(self, val: int) -> None:\n        self._buf.append(val)\n"
            "    def items(self) -> list[int]:\n        return list(self._buf)\n"
        ),
        "test_name": "test_ring_buf.py",
        "test": (
            "import unittest\nfrom ring_buf import RingBuffer\n"
            "class TestRing(unittest.TestCase):\n"
            "    def test_overwrite_oldest(self):\n"
            "        rb = RingBuffer(3)\n"
            "        for v in (1, 2, 3, 4, 5):\n            rb.push(v)\n"
            "        self.assertEqual(rb.items(), [3, 4, 5])\n"
            "        with self.assertRaises(ValueError):\n            RingBuffer(0)\n"
        ),
        "check": [sys.executable, "-m", "unittest", "-v"],
        "objective": "Fix RingBuffer in ring_buf.py to overwrite the oldest element when full and reject capacity <= 0.",
    },
    {
        "name": "systems-ttl-cache",
        "category": "systems-concurrency",
        "split": "heldout-test",
        "source": "ttl_cache.py",
        "broken": (
            "class TTLCache:\n"
            "    def __init__(self) -> None:\n        self._items: dict[str, tuple[str, float]] = {}\n"
            "    def set(self, key: str, value: str, now: float, ttl: float) -> None:\n"
            "        self._items[key] = (value, now + ttl)\n"
            "    def get(self, key: str, now: float) -> str | None:\n"
            "        row = self._items.get(key)\n"
            "        return row[0] if row else None\n"
        ),
        "solution": (
            "import threading\n\n"
            "class TTLCache:\n"
            "    def __init__(self) -> None:\n"
            "        self._lock = threading.Lock()\n"
            "        self._items: dict[str, tuple[str, float]] = {}\n"
            "    def set(self, key: str, value: str, now: float, ttl: float) -> None:\n"
            "        if ttl <= 0:\n            raise ValueError('ttl must be positive')\n"
            "        with self._lock:\n            self._items[key] = (value, now + ttl)\n"
            "    def get(self, key: str, now: float) -> str | None:\n"
            "        with self._lock:\n"
            "            row = self._items.get(key)\n"
            "            if row is None:\n                return None\n"
            "            if now >= row[1]:\n                del self._items[key]\n                return None\n"
            "            return row[0]\n"
        ),
        "test_name": "test_ttl_cache.py",
        "test": (
            "import unittest\nfrom ttl_cache import TTLCache\n"
            "class TestTTLCache(unittest.TestCase):\n"
            "    def test_expiry(self):\n"
            "        c = TTLCache()\n        c.set('k', 'v', now=10.0, ttl=5.0)\n"
            "        self.assertEqual(c.get('k', now=14.9), 'v')\n"
            "        self.assertIsNone(c.get('k', now=15.0))\n"
            "        with self.assertRaises(ValueError):\n            c.set('bad', 'x', now=0.0, ttl=0.0)\n"
        ),
        "check": [sys.executable, "-m", "unittest", "-v"],
        "objective": "Fix TTLCache in ttl_cache.py to expire entries at now >= expires_at, reject ttl <= 0, and synchronize with threading.Lock.",
    },
    {
        "name": "systems-task-barrier",
        "category": "systems-concurrency",
        "split": "heldout-test",
        "source": "dep_gate.py",
        "broken": (
            "class DependencyGate:\n"
            "    def __init__(self, required: set[str]) -> None:\n"
            "        self._required = set(required)\n        self._done: set[str] = set()\n"
            "    def complete(self, task_id: str, ok: bool) -> None:\n"
            "        self._done.add(task_id)\n"
            "    def is_ready(self) -> bool:\n        return self._required <= self._done\n"
        ),
        "solution": (
            "import threading\n\n"
            "class DependencyGate:\n"
            "    def __init__(self, required: set[str]) -> None:\n"
            "        self._lock = threading.Lock()\n"
            "        self._required = set(required)\n        self._done: set[str] = set()\n"
            "        self._failed: set[str] = set()\n"
            "    def complete(self, task_id: str, ok: bool) -> None:\n"
            "        with self._lock:\n"
            "            if ok:\n                self._done.add(task_id)\n"
            "            else:\n                self._failed.add(task_id)\n"
            "    def is_ready(self) -> bool:\n"
            "        with self._lock:\n            return not (self._required & self._failed) and self._required <= self._done\n"
        ),
        "test_name": "test_dep_gate.py",
        "test": (
            "import unittest\nfrom dep_gate import DependencyGate\n"
            "class TestGate(unittest.TestCase):\n"
            "    def test_failed_prereq_blocks(self):\n"
            "        g = DependencyGate({'a', 'b'})\n"
            "        g.complete('a', True); g.complete('b', False)\n"
            "        self.assertFalse(g.is_ready())\n"
            "        g2 = DependencyGate({'a', 'b'})\n"
            "        g2.complete('a', True); g2.complete('b', True)\n"
            "        self.assertTrue(g2.is_ready())\n"
        ),
        "check": [sys.executable, "-m", "unittest", "-v"],
        "objective": "Fix DependencyGate in dep_gate.py so failed prerequisites never unlock is_ready() and state updates are thread-safe.",
    },
    # --- Category 4: multi-hunk-refactor (2 dev, 3 heldout-test) ---
    {
        "name": "multihunk-normalizer",
        "category": "multi-hunk-refactor",
        "split": "dev",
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
    {
        "name": "parsing-semver",
        "category": "multi-hunk-refactor",
        "split": "dev",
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
        "name": "security-path-guard",
        "category": "multi-hunk-refactor",
        "split": "heldout-test",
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
        "name": "multihunk-log-redactor",
        "category": "multi-hunk-refactor",
        "split": "heldout-test",
        "source": "redactor.py",
        "broken": (
            "import re\n\n"
            "def redact_bearer(line: str) -> str:\n"
            "    return line.replace('Bearer ', 'Bearer [REDACTED]')\n\n"
            "def redact_emails(line: str) -> str:\n"
            "    return line\n"
        ),
        "solution": (
            "import re\n\n"
            "def redact_bearer(line: str) -> str:\n"
            "    return re.sub(r'Bearer\\s+[A-Za-z0-9._-]+', 'Bearer [REDACTED]', line)\n\n"
            "def redact_emails(line: str) -> str:\n"
            "    return re.sub(r'[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}', '[EMAIL]', line)\n"
        ),
        "test_name": "test_redactor.py",
        "test": (
            "import unittest\nfrom redactor import redact_bearer, redact_emails\n"
            "class TestRedactor(unittest.TestCase):\n"
            "    def test_both_redactions(self):\n"
            "        self.assertEqual(redact_bearer('Auth: Bearer tok_123.abc ok'), 'Auth: Bearer [REDACTED] ok')\n"
            "        self.assertEqual(redact_emails('user alice@example.org logged in'), 'user [EMAIL] logged in')\n"
        ),
        "check": [sys.executable, "-m", "unittest", "-v"],
        "objective": "Fix redact_bearer and redact_emails in redactor.py to mask Bearer token values and email addresses cleanly.",
    },
    {
        "name": "multihunk-cookie-parser",
        "category": "multi-hunk-refactor",
        "split": "heldout-test",
        "source": "cookies.py",
        "broken": (
            "def parse_cookie_header(header: str) -> dict[str, str]:\n"
            "    return {p.split('=')[0]: p.split('=')[1] for p in header.split(';') if '=' in p}\n\n"
            "def extract_cookie_flags(set_cookie: str) -> set[str]:\n"
            "    return set()\n"
        ),
        "solution": (
            "def parse_cookie_header(header: str) -> dict[str, str]:\n"
            "    out: dict[str, str] = {}\n"
            "    for part in header.split(';'):\n"
            "        if '=' in part:\n"
            "            k, v = part.split('=', 1)\n"
            "            out[k.strip()] = v.strip()\n"
            "    return out\n\n"
            "def extract_cookie_flags(set_cookie: str) -> set[str]:\n"
            "    parts = [p.strip() for p in set_cookie.split(';')][1:]\n"
            "    return {p.lower() for p in parts if p and '=' not in p}\n"
        ),
        "test_name": "test_cookies.py",
        "test": (
            "import unittest\nfrom cookies import extract_cookie_flags, parse_cookie_header\n"
            "class TestCookies(unittest.TestCase):\n"
            "    def test_cookies_and_flags(self):\n"
            "        self.assertEqual(parse_cookie_header('sid=abc=123; theme=dark'), {'sid': 'abc=123', 'theme': 'dark'})\n"
            "        self.assertEqual(extract_cookie_flags('sid=abc; Path=/; HttpOnly; Secure'), {'httponly', 'secure'})\n"
        ),
        "check": [sys.executable, "-m", "unittest", "-v"],
        "objective": "Fix parse_cookie_header and extract_cookie_flags in cookies.py to trim whitespace, split on first '=', and return lowercased boolean Set-Cookie flags.",
    },
]

# Legacy 7-task subset preserved for backward compatibility with v2 sample benchmarks.
CORE_FIXTURE_NAMES: tuple[str, ...] = (
    "bugfix-pricing",
    "algo-lower-bound",
    "algo-lru-cache",
    "parsing-semver",
    "systems-rate-limiter",
    "security-path-guard",
    "multihunk-normalizer",
)
FIXTURES = SUITE

MOCK_MODELS: tuple[str, ...] = (
    "mock-frontier-9b:q8_0",
    "mock-coder-7b:q4_K_M",
    "mock-fast-1.5b:q4_0",
)


def select_fixtures(
    *,
    split: str = "all",
    categories: Sequence[str] | None = None,
    names: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    rows = list(SUITE)
    if split != "all":
        if split not in SPLITS:
            raise ValueError(f"Unknown split {split!r}; choose from all, dev, heldout-test")
        rows = [r for r in rows if r.get("split") == split]
    if categories:
        cat_set = set(categories)
        rows = [r for r in rows if r.get("category") in cat_set]
    if names:
        name_set = set(names)
        rows = [r for r in rows if r.get("name") in name_set]
    return rows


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
            "mock-lora-7b:v1": "sha256:mocklora00000000000000000000000000000000000000000000000000000004",
            "mock-fast-1.5b:q4_0": "sha256:mock1b0000000000000000000000000000000000000000000000000000000003",
        }
        return {
            model_tag: {
                "name": model_tag,
                "size": 4_000_000_000,
                "digest": digests.get(
                    model_tag,
                    "sha256:mock000000000000000000000000000000000000000000000000000000000000",
                ),
            }
        }

    def generator(model: str, system: str, payload: Mapping[str, Any]) -> models.GenerationResult:
        nonlocal call_count
        call_count += 1
        is_repair = "check_failures" in payload

        if model_tag == "mock-frontier-9b:q8_0":
            eval_tokens, eval_ns, prefill_ns = 110, 2_500_000_000, 180_000_000  # 44.0 tok/s, 180ms TTFT
            if name in {"systems-rate-limiter", "systems-ttl-cache"} and not is_repair:
                partial = broken + "\n# first attempt missed boundary\n"
                data = {"summary": "Partial boundary fix", "changes": [{"path": source, "content": partial}]}
            else:
                data = {"summary": f"Fix {name}", "changes": [{"path": source, "content": solution}]}
        elif model_tag == "mock-lora-7b:v1":
            # LoRA fine-tuned 7B: higher 1st-try accuracy, zero schema errors, recovers hard concurrency tasks!
            eval_tokens, eval_ns, prefill_ns = 125, 1_923_076_923, 135_000_000  # 65.0 tok/s, 135ms TTFT
            if name in {"algo-lru-cache", "systems-ttl-cache"} and not is_repair:
                partial = broken + "\n# initial attempt needs repair\n"
                data = {"summary": "Initial attempt", "changes": [{"path": source, "content": partial}]}
            elif name == "algo-edit-distance" and not is_repair:
                partial = broken + "\n# off-by-one first draft\n"
                data = {"summary": "Initial DP attempt", "changes": [{"path": source, "content": partial}]}
            else:
                data = {"summary": f"LoRA fix for {name}", "changes": [{"path": source, "content": solution}]}
        elif model_tag == "mock-coder-7b:q4_K_M":
            eval_tokens, eval_ns, prefill_ns = 130, 2_000_000_000, 145_000_000  # 65.0 tok/s, 145ms TTFT
            hard_fail = {"security-path-guard", "algo-edit-distance", "systems-task-barrier"}
            repair_needed = {
                "algo-lru-cache",
                "parsing-semver",
                "bugfix-csv-quoting",
                "systems-ttl-cache",
                "multihunk-log-redactor",
            }
            if name in hard_fail:
                weak = broken + "\n# unresolved edge case\n"
                data = {"summary": "Incomplete edge case fix", "changes": [{"path": source, "content": weak}]}
            elif name in repair_needed and not is_repair:
                partial = broken + "\n# first attempt incomplete\n"
                data = {"summary": "Partial attempt", "changes": [{"path": source, "content": partial}]}
            else:
                data = {"summary": f"Fix {name}", "changes": [{"path": source, "content": solution}]}
        else:
            eval_tokens, eval_ns, prefill_ns = 145, 1_250_000_000, 85_000_000  # 116.0 tok/s, 85ms TTFT
            solvable = {
                "bugfix-pricing",
                "algo-lower-bound",
                "bugfix-iso-duration",
                "systems-ring-buffer",
                "multihunk-cookie-parser",
            }
            if name in solvable:
                data = {"summary": f"Fix {name}", "changes": [{"path": source, "content": solution}]}
            elif name == "multihunk-normalizer":
                if call_count == 1 and "retry_feedback" not in payload:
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
            prompt_eval_duration_ns=prefill_ns,
            load_duration_ns=25_000_000,
            eval_duration_ns=eval_ns,
            total_duration_ns=eval_ns + prefill_ns + 25_000_000,
        )

    return loader, generator


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return round(ordered[lo], 2)
    weight = rank - lo
    return round(ordered[lo] * (1.0 - weight) + ordered[hi] * weight, 2)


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
        error_type: str | None = None
        if not passed:
            cand_exits = [c.get("exit") for c in candidate if isinstance(c, dict)]
            cand_timed_out = any(bool(c.get("timed_out")) or c.get("exit") is None for c in candidate if isinstance(c, dict))
            cand_out = "\n".join(str(c.get("output", ""))[-500:] for c in candidate if isinstance(c, dict))
            error_type = dataset.classify_failure(
                "parse_or_apply" if not result.get("patch_apply_ok") else "repair",
                error=result.get("error") or result.get("repair_note"),
                check_exits=cand_exits,
                timed_out=cand_timed_out,
                output=cand_out,
            )

        row: dict[str, Any] = {
            "fixture": str(fixture["name"]),
            "category": str(fixture.get("category", "general")),
            "split": str(fixture.get("split", "heldout-test")),
            "model": requested,
            "model_digest": result.get("model_digest"),
            "passed": bool(passed),
            "passed_first_try": bool(passed and repair_iterations == 0),
            "patch_applied": bool(result.get("patch_apply_ok")),
            "schema_first_try": schema_attempts == 1,
            "repair_iterations": repair_iterations,
            "status": result["status"],
            "seconds": result.get("seconds"),
            "ttft_ms": telemetry.get("ttft_ms"),
            "cold_ttft_ms": telemetry.get("cold_ttft_ms"),
            "tokens_per_sec": telemetry.get("tokens_per_sec"),
            "eval_tokens": telemetry.get("eval_count"),
            "peak_rss_mb": telemetry.get("peak_rss_mb"),
            "error_type": error_type,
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


def summarize_model(model_tag: str, rows: Sequence[Mapping[str, Any]], *, label: str | None = None) -> dict[str, Any]:
    total = len(rows)
    taxonomy = {cat: 0 for cat in dataset.FAILURE_TAXONOMY_CATEGORIES}
    if total == 0:
        return {
            "label": label or model_tag,
            "model": model_tag,
            "tasks": 0,
            "passed": 0,
            "pass_at_1": 0.0,
            "first_try_pass_rate": 0.0,
            "repair_gain": 0.0,
            "repair_recovery_rate": 0.0,
            "patch_apply_rate": 0.0,
            "schema_compliance_rate": 0.0,
            "avg_repair_iterations": 0.0,
            "avg_ttft_ms": None,
            "avg_tokens_per_sec": None,
            "median_seconds": 0.0,
            "p50_seconds": 0.0,
            "p95_seconds": 0.0,
            "peak_rss_mb": None,
            "error_taxonomy": taxonomy,
            "category_pass_rates": {},
        }
    passed = sum(1 for r in rows if r["passed"])
    first_try = sum(1 for r in rows if r.get("passed_first_try"))
    applied = sum(1 for r in rows if r.get("patch_applied"))
    schema_ok = sum(1 for r in rows if r.get("schema_first_try"))
    repairs = [int(r.get("repair_iterations") or 0) for r in rows]
    tok_rates = [float(r["tokens_per_sec"]) for r in rows if isinstance(r.get("tokens_per_sec"), (int, float))]
    ttfts = [float(r["ttft_ms"]) for r in rows if isinstance(r.get("ttft_ms"), (int, float))]
    latencies = [float(r["seconds"]) for r in rows if isinstance(r.get("seconds"), (int, float))]
    rss_vals = [float(r["peak_rss_mb"]) for r in rows if isinstance(r.get("peak_rss_mb"), (int, float))]

    for r in rows:
        et = r.get("error_type")
        if isinstance(et, str) and et in taxonomy:
            taxonomy[et] += 1

    cat_pass: dict[str, float] = {}
    for cat in sorted({str(r.get("category", "general")) for r in rows}):
        cat_rows = [r for r in rows if str(r.get("category", "general")) == cat]
        cat_pass[cat] = round(sum(1 for r in cat_rows if r["passed"]) / len(cat_rows), 4)

    pass_at_1 = round(passed / total, 4)
    first_try_rate = round(first_try / total, 4)
    initial_failures = total - first_try
    recovered = passed - first_try
    recovery_rate = round(recovered / initial_failures, 4) if initial_failures > 0 else 0.0
    p50 = round(statistics.median(latencies), 2) if latencies else 0.0

    return {
        "label": label or model_tag,
        "model": model_tag,
        "model_digest": next((r.get("model_digest") for r in rows if r.get("model_digest")), None),
        "tasks": total,
        "passed": passed,
        "pass_at_1": pass_at_1,
        "first_try_pass_rate": first_try_rate,
        "repair_gain": round(pass_at_1 - first_try_rate, 4),
        "repair_recovery_rate": recovery_rate,
        "patch_apply_rate": round(applied / total, 4),
        "schema_compliance_rate": round(schema_ok / total, 4),
        "avg_repair_iterations": round(sum(repairs) / total, 2),
        "avg_ttft_ms": round(sum(ttfts) / len(ttfts), 1) if ttfts else None,
        "avg_tokens_per_sec": round(sum(tok_rates) / len(tok_rates), 1) if tok_rates else None,
        "median_seconds": p50,
        "p50_seconds": p50,
        "p95_seconds": _percentile(latencies, 95.0),
        "peak_rss_mb": round(max(rss_vals), 1) if rss_vals else None,
        "error_taxonomy": taxonomy,
        "category_pass_rates": cat_pass,
    }


def run_benchmark(
    model_tags: Sequence[str],
    *,
    fixtures: Sequence[Mapping[str, Any]] | None = None,
    split: str = "all",
    backend: str = checks.LOCAL_BACKEND,
    max_repairs: int = worker.DEFAULT_MAX_REPAIRS,
    temperature: float = models.DEFAULT_TEMPERATURE,
    seed: int | None = models.DEFAULT_SEED,
    mock: bool = False,
    timeout: float | None = 30.0,
) -> dict[str, Any]:
    selected_fixtures = list(fixtures) if fixtures is not None else select_fixtures(split=split)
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
        "split": split,
        "created_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "config": {
            "backend": backend,
            "temperature": temperature,
            "seed": seed,
            "max_repairs": max_repairs,
            "split": split,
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


def run_ablation(
    *,
    base_model: str | None = None,
    finetuned_model: str | None = None,
    fixtures: Sequence[Mapping[str, Any]] | None = None,
    split: str = "heldout-test",
    backend: str = checks.LOCAL_BACKEND,
    max_repairs: int = worker.DEFAULT_MAX_REPAIRS,
    temperature: float = models.DEFAULT_TEMPERATURE,
    seed: int | None = models.DEFAULT_SEED,
    mock: bool = False,
    timeout: float | None = 30.0,
) -> dict[str, Any]:
    """Run controlled 3-arm ablation: Base (0-repair) vs Base + Repair vs LoRA Fine-Tuned + Repair."""
    selected_fixtures = list(fixtures) if fixtures is not None else select_fixtures(split=split)
    base_tag = base_model or ("mock-coder-7b:q4_K_M" if mock else None)
    ft_tag = finetuned_model or ("mock-lora-7b:v1" if mock else None)
    if not base_tag:
        raise ValueError("Provide a base model tag or pass --mock for ablation")

    arm_specs: list[tuple[str, str, int]] = [
        ("Base (0-repair)", base_tag, 0),
        (f"Base + Repair (k={max_repairs})", base_tag, max_repairs),
    ]
    if ft_tag:
        arm_specs.append((f"LoRA Fine-Tuned + Repair (k={max_repairs})", ft_tag, max_repairs))

    arms: list[dict[str, Any]] = []
    all_trials: list[dict[str, Any]] = []
    for label, tag, repairs in arm_specs:
        arm_rows = [
            trial(
                fixture,
                tag,
                backend=backend,
                max_repairs=repairs,
                temperature=temperature,
                seed=seed,
                mock=mock,
                timeout=timeout,
            )
            for fixture in selected_fixtures
        ]
        summary = summarize_model(tag, arm_rows, label=label)
        summary["max_repairs"] = repairs
        arms.append(summary)
        for row in arm_rows:
            all_trials.append({**row, "arm": label, "max_repairs": repairs})

    return {
        "report_type": "ablation",
        "suite_version": SUITE_VERSION,
        "mode": "mock" if mock else "live",
        "split": split,
        "created_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "config": {
            "backend": backend,
            "temperature": temperature,
            "seed": seed,
            "max_repairs": max_repairs,
            "split": split,
            "tasks": [str(f["name"]) for f in selected_fixtures],
        },
        "environment": {
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "git_version": repo.git_version(),
        },
        "arms": arms,
        "trials": all_trials,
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
        f"- **Mode:** `{mode}` | **Split:** `{cfg.get('split', 'all')}` | **Backend:** `{cfg.get('backend')}` | "
        f"**Temperature:** `{cfg.get('temperature')}` | **Seed:** `{cfg.get('seed')}` | "
        f"**Max Repairs:** `{cfg.get('max_repairs')}`",
        "",
        "| Rank | Model | pass@1 | 1st-Try | Repair Gain | Patch Apply | Schema 1st-Try | TTFT (ms) | Throughput (tok/s) | p50 / p95 | Peak RSS |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rank, row in enumerate(report.get("leaderboard", []), start=1):
        tok_str = f"{row['avg_tokens_per_sec']:.1f}" if row.get("avg_tokens_per_sec") is not None else "n/a"
        ttft_str = f"{row['avg_ttft_ms']:.1f}" if row.get("avg_ttft_ms") is not None else "n/a"
        rss_str = f"{row['peak_rss_mb']:.1f} MB" if row.get("peak_rss_mb") is not None else "n/a"
        gain_str = f"+{_pct(row['repair_gain'])}" if row["repair_gain"] > 0 else _pct(row["repair_gain"])
        lines.append(
            f"| {rank} | `{row['model']}` | **{_pct(row['pass_at_1'])}** ({row['passed']}/{row['tasks']}) "
            f"| {_pct(row['first_try_pass_rate'])} | {gain_str} | {_pct(row['patch_apply_rate'])} "
            f"| {_pct(row['schema_compliance_rate'])} | {ttft_str} | {tok_str} "
            f"| {row['p50_seconds']:.2f}s / {row['p95_seconds']:.2f}s | {rss_str} |"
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


def render_ablation_markdown(report: Mapping[str, Any]) -> str:
    cfg = report.get("config", {})
    mode = str(report.get("mode", "live"))
    arms = list(report.get("arms", []))
    note = (
        "Controlled mock ablation exercising the full Git snapshot, patch validation, isolated unittest, and self-healing repair loop."
        if mode == "mock"
        else "Live local Ollama ablation comparing base, repair-loop, and MLX LoRA fine-tuned models."
    )
    lines = [
        f"# Local Engineer Ablation Study (`suite v{report.get('suite_version', SUITE_VERSION)}` · `{cfg.get('split', 'heldout-test')}`)",
        "",
        f"> {note}",
        "",
        f"- **Mode:** `{mode}` | **Split:** `{cfg.get('split')}` ({len(cfg.get('tasks', []))} tasks) | "
        f"**Backend:** `{cfg.get('backend')}` | **Temperature:** `{cfg.get('temperature')}` | **Seed:** `{cfg.get('seed')}`",
        "",
        "## Headline Comparison",
        "",
        "| Arm | Model | 1st-Try pass@1 | Post-Repair pass@1 | Repair Recovery | Patch Apply | TTFT (ms) | Decode (tok/s) | Latency p50 / p95 | Peak RSS |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in arms:
        ttft_str = f"{arm['avg_ttft_ms']:.1f}" if arm.get("avg_ttft_ms") is not None else "n/a"
        tok_str = f"{arm['avg_tokens_per_sec']:.1f}" if arm.get("avg_tokens_per_sec") is not None else "n/a"
        rss_str = f"{arm['peak_rss_mb']:.1f} MB" if arm.get("peak_rss_mb") is not None else "n/a"
        lines.append(
            f"| **{arm['label']}** | `{arm['model']}` | {_pct(arm['first_try_pass_rate'])} "
            f"| **{_pct(arm['pass_at_1'])}** ({arm['passed']}/{arm['tasks']}) "
            f"| {_pct(arm['repair_recovery_rate'])} | {_pct(arm['patch_apply_rate'])} "
            f"| {ttft_str} | {tok_str} | {arm['p50_seconds']:.2f}s / {arm['p95_seconds']:.2f}s | {rss_str} |"
        )

    all_cats = sorted({cat for arm in arms for cat in arm.get("category_pass_rates", {})})
    if all_cats:
        lines.extend(["", "## Pass@1 by Category", ""])
        lines.append("| Arm | " + " | ".join(all_cats) + " |")
        lines.append("|---|" + "|".join("---:" for _ in all_cats) + "|")
        for arm in arms:
            rates = arm.get("category_pass_rates", {})
            lines.append(
                f"| **{arm['label']}** | " + " | ".join(_pct(float(rates.get(c, 0.0))) for c in all_cats) + " |"
            )

    lines.extend(["", "## Error Taxonomy Breakdown (Unresolved Failures)", ""])
    cats = list(dataset.FAILURE_TAXONOMY_CATEGORIES)
    lines.append("| Arm | " + " | ".join(cats) + " |")
    lines.append("|---|" + "|".join("---:" for _ in cats) + "|")
    for arm in arms:
        tax = arm.get("error_taxonomy", {})
        lines.append(f"| **{arm['label']}** | " + " | ".join(str(tax.get(c, 0)) for c in cats) + " |")

    return "\n".join(lines) + "\n"


def resolve_backend(choice: str) -> str:
    if choice == "local":
        return checks.LOCAL_BACKEND
    if choice == "macos":
        if sys.platform != "darwin":
            raise ValueError("The macos check backend requires macOS")
        return macos.BACKEND
    return choice


def heldout_fingerprints() -> list[dataset.HeldoutFingerprint]:
    """Build deterministic leakage-guard fingerprints for all heldout-test evaluation tasks."""
    fps: list[dataset.HeldoutFingerprint] = []
    for item in SUITE:
        if item.get("split") != "heldout-test":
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
