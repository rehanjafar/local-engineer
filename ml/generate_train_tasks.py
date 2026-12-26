"""Leakage-checked, self-verifying 56-task Python training corpus generator for local-engineer."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from engineer import checks, dataset, evaluate, repo, worker
from engineer.store import Store


def _build_bugfix_tasks() -> list[dict[str, Any]]:
    """14 distinct bugfix tasks (finance, encoding, calendar, math, validation)."""
    tasks: list[dict[str, Any]] = [
        {
            "name": "train-bugfix-celsius-fahrenheit",
            "category": "bugfix",
            "source": "scales.py",
            "broken": "def celsius_to_fahrenheit(c: float) -> float:\n    return c * 9.0 / 5.0 - 32.0\n",
            "solution": "def celsius_to_fahrenheit(c: float) -> float:\n    return c * 9.0 / 5.0 + 32.0\n",
            "test_name": "test_scales.py",
            "test": (
                "import unittest\nfrom scales import celsius_to_fahrenheit\n"
                "class T(unittest.TestCase):\n"
                "    def test_points(self):\n"
                "        self.assertAlmostEqual(celsius_to_fahrenheit(0.0), 32.0)\n"
                "        self.assertAlmostEqual(celsius_to_fahrenheit(100.0), 212.0)\n"
                "        self.assertAlmostEqual(celsius_to_fahrenheit(-40.0), -40.0)\n"
            ),
            "objective": "Fix celsius_to_fahrenheit in scales.py so it adds 32.0 instead of subtracting 32.0.",
        },
        {
            "name": "train-bugfix-leap-year",
            "category": "bugfix",
            "source": "calendar_util.py",
            "broken": "def is_leap_year(year: int) -> bool:\n    return year % 4 == 0\n",
            "solution": "def is_leap_year(year: int) -> bool:\n    return (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0)\n",
            "test_name": "test_calendar_util.py",
            "test": (
                "import unittest\nfrom calendar_util import is_leap_year\n"
                "class T(unittest.TestCase):\n"
                "    def test_gregorian(self):\n"
                "        self.assertTrue(is_leap_year(2024))\n"
                "        self.assertFalse(is_leap_year(1900))\n"
                "        self.assertTrue(is_leap_year(2000))\n"
                "        self.assertFalse(is_leap_year(2023))\n"
            ),
            "objective": "Fix is_leap_year in calendar_util.py to implement full Gregorian century rules (100/400).",
        },
        {
            "name": "train-bugfix-clamp-bounds",
            "category": "bugfix",
            "source": "bounds.py",
            "broken": (
                "def clamp(value: float, low: float, high: float) -> float:\n"
                "    if value < low:\n        return high\n"
                "    if value > high:\n        return low\n"
                "    return value\n"
            ),
            "solution": (
                "def clamp(value: float, low: float, high: float) -> float:\n"
                "    if low > high:\n        raise ValueError('low must be <= high')\n"
                "    if value < low:\n        return low\n"
                "    if value > high:\n        return high\n"
                "    return value\n"
            ),
            "test_name": "test_bounds.py",
            "test": (
                "import unittest\nfrom bounds import clamp\n"
                "class T(unittest.TestCase):\n"
                "    def test_clamp(self):\n"
                "        self.assertEqual(clamp(-5, 0, 10), 0)\n"
                "        self.assertEqual(clamp(15, 0, 10), 10)\n"
                "        self.assertEqual(clamp(5, 0, 10), 5)\n"
                "        with self.assertRaises(ValueError):\n            clamp(5, 10, 0)\n"
            ),
            "objective": "Fix clamp in bounds.py so out-of-range values snap to the nearest bound and low > high raises ValueError.",
        },
        {
            "name": "train-bugfix-rle-encode",
            "category": "bugfix",
            "source": "rle.py",
            "broken": (
                "def rle_encode(text: str) -> list[tuple[str, int]]:\n"
                "    if not text:\n        return []\n"
                "    out: list[tuple[str, int]] = []\n"
                "    cur, count = text[0], 1\n"
                "    for ch in text[1:]:\n"
                "        if ch == cur:\n            count += 1\n"
                "        else:\n            out.append((cur, count))\n            cur, count = ch, 1\n"
                "    return out\n"
            ),
            "solution": (
                "def rle_encode(text: str) -> list[tuple[str, int]]:\n"
                "    if not text:\n        return []\n"
                "    out: list[tuple[str, int]] = []\n"
                "    cur, count = text[0], 1\n"
                "    for ch in text[1:]:\n"
                "        if ch == cur:\n            count += 1\n"
                "        else:\n            out.append((cur, count))\n            cur, count = ch, 1\n"
                "    out.append((cur, count))\n"
                "    return out\n"
            ),
            "test_name": "test_rle.py",
            "test": (
                "import unittest\nfrom rle import rle_encode\n"
                "class T(unittest.TestCase):\n"
                "    def test_runs(self):\n"
                "        self.assertEqual(rle_encode('aaabbc'), [('a', 3), ('b', 2), ('c', 1)])\n"
                "        self.assertEqual(rle_encode('x'), [('x', 1)])\n"
                "        self.assertEqual(rle_encode(''), [])\n"
            ),
            "objective": "Fix rle_encode in rle.py so the final character run is appended before returning.",
        },
        {
            "name": "train-bugfix-roman-to-int",
            "category": "bugfix",
            "source": "roman.py",
            "broken": (
                "VALUES = {'I': 1, 'V': 5, 'X': 10, 'L': 50, 'C': 100, 'D': 500, 'M': 1000}\n\n"
                "def roman_to_int(numeral: str) -> int:\n"
                "    return sum(VALUES[ch] for ch in numeral)\n"
            ),
            "solution": (
                "VALUES = {'I': 1, 'V': 5, 'X': 10, 'L': 50, 'C': 100, 'D': 500, 'M': 1000}\n\n"
                "def roman_to_int(numeral: str) -> int:\n"
                "    total = 0\n"
                "    for idx, ch in enumerate(numeral):\n"
                "        val = VALUES[ch]\n"
                "        if idx + 1 < len(numeral) and val < VALUES[numeral[idx + 1]]:\n"
                "            total -= val\n"
                "        else:\n"
                "            total += val\n"
                "    return total\n"
            ),
            "test_name": "test_roman.py",
            "test": (
                "import unittest\nfrom roman import roman_to_int\n"
                "class T(unittest.TestCase):\n"
                "    def test_subtractive(self):\n"
                "        self.assertEqual(roman_to_int('MCMXCIV'), 1994)\n"
                "        self.assertEqual(roman_to_int('XLII'), 42)\n"
                "        self.assertEqual(roman_to_int('IX'), 9)\n"
            ),
            "objective": "Fix roman_to_int in roman.py to handle subtractive numeral pairs such as IV, IX, XL, XC, CD, and CM.",
        },
        {
            "name": "train-bugfix-pagination-slice",
            "category": "bugfix",
            "source": "paging.py",
            "broken": (
                "def paginate(items: list[int], page: int, per_page: int) -> list[int]:\n"
                "    start = page * per_page\n"
                "    return items[start : start + per_page]\n"
            ),
            "solution": (
                "def paginate(items: list[int], page: int, per_page: int) -> list[int]:\n"
                "    if page < 1 or per_page < 1:\n"
                "        raise ValueError('page and per_page must be >= 1')\n"
                "    start = (page - 1) * per_page\n"
                "    return items[start : start + per_page]\n"
            ),
            "test_name": "test_paging.py",
            "test": (
                "import unittest\nfrom paging import paginate\n"
                "class T(unittest.TestCase):\n"
                "    def test_one_indexed(self):\n"
                "        self.assertEqual(paginate([1, 2, 3, 4, 5], 1, 2), [1, 2])\n"
                "        self.assertEqual(paginate([1, 2, 3, 4, 5], 3, 2), [5])\n"
                "        with self.assertRaises(ValueError):\n            paginate([1, 2], 0, 2)\n"
            ),
            "objective": "Fix paginate in paging.py to use 1-indexed page numbers and reject page < 1 or per_page < 1.",
        },
        {
            "name": "train-bugfix-moving-average",
            "category": "bugfix",
            "source": "rolling.py",
            "broken": (
                "def moving_average(values: list[float], window: int) -> list[float]:\n"
                "    return [sum(values[i : i + window]) / window for i in range(len(values) - window)]\n"
            ),
            "solution": (
                "def moving_average(values: list[float], window: int) -> list[float]:\n"
                "    if window <= 0:\n        raise ValueError('window must be positive')\n"
                "    if window > len(values):\n        return []\n"
                "    return [sum(values[i : i + window]) / window for i in range(len(values) - window + 1)]\n"
            ),
            "test_name": "test_rolling.py",
            "test": (
                "import unittest\nfrom rolling import moving_average\n"
                "class T(unittest.TestCase):\n"
                "    def test_windows(self):\n"
                "        self.assertEqual(moving_average([2.0, 4.0, 6.0, 8.0], 2), [3.0, 5.0, 7.0])\n"
                "        self.assertEqual(moving_average([5.0], 2), [])\n"
                "        with self.assertRaises(ValueError):\n            moving_average([1.0], 0)\n"
            ),
            "objective": "Fix moving_average in rolling.py so the final window is included and window <= 0 raises ValueError.",
        },
        {
            "name": "train-bugfix-matrix-transpose",
            "category": "bugfix",
            "source": "matrix.py",
            "broken": (
                "def transpose(grid: list[list[int]]) -> list[list[int]]:\n"
                "    return [[grid[r][c] for r in range(len(grid))] for c in range(len(grid))]\n"
            ),
            "solution": (
                "def transpose(grid: list[list[int]]) -> list[list[int]]:\n"
                "    if not grid or not grid[0]:\n        return []\n"
                "    cols = len(grid[0])\n"
                "    return [[grid[r][c] for r in range(len(grid))] for c in range(cols)]\n"
            ),
            "test_name": "test_matrix.py",
            "test": (
                "import unittest\nfrom matrix import transpose\n"
                "class T(unittest.TestCase):\n"
                "    def test_rectangular(self):\n"
                "        self.assertEqual(transpose([[1, 2, 3], [4, 5, 6]]), [[1, 4], [2, 5], [3, 6]])\n"
                "        self.assertEqual(transpose([]), [])\n"
            ),
            "objective": "Fix transpose in matrix.py to handle rectangular matrices and empty inputs without IndexError.",
        },
        {
            "name": "train-bugfix-base36-encode",
            "category": "bugfix",
            "source": "base36.py",
            "broken": (
                "ALPHABET = '0123456789abcdefghijklmnopqrstuvwxyz'\n\n"
                "def to_base36(n: int) -> str:\n"
                "    digits = []\n"
                "    while n > 0:\n"
                "        n, rem = divmod(n, 36)\n"
                "        digits.append(ALPHABET[rem])\n"
                "    return ''.join(digits)\n"
            ),
            "solution": (
                "ALPHABET = '0123456789abcdefghijklmnopqrstuvwxyz'\n\n"
                "def to_base36(n: int) -> str:\n"
                "    if n < 0:\n        return '-' + to_base36(-n)\n"
                "    if n == 0:\n        return '0'\n"
                "    digits = []\n"
                "    while n > 0:\n"
                "        n, rem = divmod(n, 36)\n"
                "        digits.append(ALPHABET[rem])\n"
                "    return ''.join(reversed(digits))\n"
            ),
            "test_name": "test_base36.py",
            "test": (
                "import unittest\nfrom base36 import to_base36\n"
                "class T(unittest.TestCase):\n"
                "    def test_encode(self):\n"
                "        self.assertEqual(to_base36(0), '0')\n"
                "        self.assertEqual(to_base36(35), 'z')\n"
                "        self.assertEqual(to_base36(36), '10')\n"
                "        self.assertEqual(to_base36(-71), '-1z')\n"
            ),
            "objective": "Fix to_base36 in base36.py to reverse collected digits, handle 0 as '0', and preserve negative signs.",
        },
        {
            "name": "train-bugfix-compound-interest",
            "category": "bugfix",
            "source": "finance.py",
            "broken": (
                "def compound(principal: float, annual_rate: float, periods_per_year: int, years: int) -> float:\n"
                "    return round(principal * (1 + annual_rate) ** (periods_per_year * years), 2)\n"
            ),
            "solution": (
                "def compound(principal: float, annual_rate: float, periods_per_year: int, years: int) -> float:\n"
                "    if periods_per_year <= 0:\n        raise ValueError('periods_per_year must be positive')\n"
                "    return round(principal * (1 + annual_rate / periods_per_year) ** (periods_per_year * years), 2)\n"
            ),
            "test_name": "test_finance.py",
            "test": (
                "import unittest\nfrom finance import compound\n"
                "class T(unittest.TestCase):\n"
                "    def test_monthly(self):\n"
                "        self.assertEqual(compound(1000.0, 0.12, 12, 1), 1126.83)\n"
                "        with self.assertRaises(ValueError):\n            compound(1000.0, 0.05, 0, 1)\n"
            ),
            "objective": "Fix compound in finance.py to divide annual_rate by periods_per_year and reject non-positive periods.",
        },
        {
            "name": "train-bugfix-palindrome-clean",
            "category": "bugfix",
            "source": "palindrome.py",
            "broken": "def is_palindrome(text: str) -> bool:\n    return text == text[::-1]\n",
            "solution": (
                "def is_palindrome(text: str) -> bool:\n"
                "    cleaned = ''.join(ch.lower() for ch in text if ch.isalnum())\n"
                "    return cleaned == cleaned[::-1]\n"
            ),
            "test_name": "test_palindrome.py",
            "test": (
                "import unittest\nfrom palindrome import is_palindrome\n"
                "class T(unittest.TestCase):\n"
                "    def test_phrases(self):\n"
                "        self.assertTrue(is_palindrome('A man, a plan, a canal: Panama'))\n"
                "        self.assertFalse(is_palindrome('race a car'))\n"
                "        self.assertTrue(is_palindrome(''))\n"
            ),
            "objective": "Fix is_palindrome in palindrome.py to ignore punctuation, spaces, and case.",
        },
        {
            "name": "train-bugfix-duration-hms",
            "category": "bugfix",
            "source": "clock.py",
            "broken": (
                "def format_hms(total_seconds: int) -> str:\n"
                "    hours = total_seconds // 3600\n"
                "    minutes = total_seconds // 60\n"
                "    seconds = total_seconds % 60\n"
                "    return f'{hours:02d}:{minutes:02d}:{seconds:02d}'\n"
            ),
            "solution": (
                "def format_hms(total_seconds: int) -> str:\n"
                "    if total_seconds < 0:\n        raise ValueError('seconds must be non-negative')\n"
                "    hours, rem = divmod(total_seconds, 3600)\n"
                "    minutes, seconds = divmod(rem, 60)\n"
                "    return f'{hours:02d}:{minutes:02d}:{seconds:02d}'\n"
            ),
            "test_name": "test_clock.py",
            "test": (
                "import unittest\nfrom clock import format_hms\n"
                "class T(unittest.TestCase):\n"
                "    def test_hms(self):\n"
                "        self.assertEqual(format_hms(3661), '01:01:01')\n"
                "        self.assertEqual(format_hms(59), '00:00:59')\n"
                "        with self.assertRaises(ValueError):\n            format_hms(-1)\n"
            ),
            "objective": "Fix format_hms in clock.py so minutes are modulo 60 and negative durations raise ValueError.",
        },
        {
            "name": "train-bugfix-isbn10-check",
            "category": "bugfix",
            "source": "isbn.py",
            "broken": (
                "def valid_isbn10(code: str) -> bool:\n"
                "    digits = code.replace('-', '')\n"
                "    if len(digits) != 10 or not digits.isdigit():\n        return False\n"
                "    return sum((i + 1) * int(d) for i, d in enumerate(digits)) % 11 == 0\n"
            ),
            "solution": (
                "def valid_isbn10(code: str) -> bool:\n"
                "    digits = code.replace('-', '').upper()\n"
                "    if len(digits) != 10:\n        return False\n"
                "    total = 0\n"
                "    for idx, ch in enumerate(digits):\n"
                "        if ch == 'X' and idx == 9:\n            val = 10\n"
                "        elif ch.isdigit():\n            val = int(ch)\n"
                "        else:\n            return False\n"
                "        total += (10 - idx) * val\n"
                "    return total % 11 == 0\n"
            ),
            "test_name": "test_isbn.py",
            "test": (
                "import unittest\nfrom isbn import valid_isbn10\n"
                "class T(unittest.TestCase):\n"
                "    def test_isbn10(self):\n"
                "        self.assertTrue(valid_isbn10('0-306-40615-2'))\n"
                "        self.assertTrue(valid_isbn10('0-8044-2957-X'))\n"
                "        self.assertFalse(valid_isbn10('0-306-40615-3'))\n"
            ),
            "objective": "Fix valid_isbn10 in isbn.py to support trailing 'X' check digit (10) and descending weights 10..1.",
        },
        {
            "name": "train-bugfix-pct-change",
            "category": "bugfix",
            "source": "metrics_math.py",
            "broken": (
                "def pct_change(old: float, new: float) -> float:\n"
                "    return round((new - old) / new * 100.0, 2)\n"
            ),
            "solution": (
                "def pct_change(old: float, new: float) -> float:\n"
                "    if old == 0:\n        raise ZeroDivisionError('old value cannot be zero')\n"
                "    return round((new - old) / abs(old) * 100.0, 2)\n"
            ),
            "test_name": "test_metrics_math.py",
            "test": (
                "import unittest\nfrom metrics_math import pct_change\n"
                "class T(unittest.TestCase):\n"
                "    def test_pct(self):\n"
                "        self.assertEqual(pct_change(100.0, 125.0), 25.0)\n"
                "        self.assertEqual(pct_change(80.0, 60.0), -25.0)\n"
                "        with self.assertRaises(ZeroDivisionError):\n            pct_change(0.0, 10.0)\n"
            ),
            "objective": "Fix pct_change in metrics_math.py to divide by abs(old) and raise ZeroDivisionError when old is 0.",
        },
    ]
    return tasks


def _build_data_structure_tasks() -> list[dict[str, Any]]:
    """14 distinct data structure tasks."""
    return [
        {
            "name": "train-ds-min-stack",
            "category": "data-structures",
            "source": "min_stack.py",
            "broken": (
                "class MinStack:\n"
                "    def __init__(self) -> None:\n        self._items: list[int] = []\n"
                "    def push(self, val: int) -> None:\n        self._items.append(val)\n"
                "    def pop(self) -> int:\n        return self._items.pop()\n"
                "    def get_min(self) -> int:\n        return self._items[-1]\n"
            ),
            "solution": (
                "class MinStack:\n"
                "    def __init__(self) -> None:\n        self._items: list[int] = []\n        self._mins: list[int] = []\n"
                "    def push(self, val: int) -> None:\n"
                "        self._items.append(val)\n"
                "        self._mins.append(val if not self._mins else min(val, self._mins[-1]))\n"
                "    def pop(self) -> int:\n"
                "        self._mins.pop()\n        return self._items.pop()\n"
                "    def get_min(self) -> int:\n        return self._mins[-1]\n"
            ),
            "test_name": "test_min_stack.py",
            "test": (
                "import unittest\nfrom min_stack import MinStack\n"
                "class T(unittest.TestCase):\n"
                "    def test_min(self):\n"
                "        s = MinStack()\n        s.push(5); s.push(2); s.push(4); s.push(2)\n"
                "        self.assertEqual(s.get_min(), 2)\n        s.pop()\n"
                "        self.assertEqual(s.get_min(), 2)\n        s.pop(); s.pop()\n"
                "        self.assertEqual(s.get_min(), 5)\n"
            ),
            "objective": "Fix MinStack in min_stack.py to track the running minimum in O(1) time across push and pop.",
        },
        {
            "name": "train-ds-union-find",
            "category": "data-structures",
            "source": "dsu.py",
            "broken": (
                "class UnionFind:\n"
                "    def __init__(self, n: int) -> None:\n        self.parent = list(range(n))\n"
                "    def find(self, x: int) -> int:\n        return self.parent[x]\n"
                "    def union(self, a: int, b: int) -> bool:\n"
                "        ra, rb = self.find(a), self.find(b)\n"
                "        if ra == rb:\n            return False\n"
                "        self.parent[ra] = rb\n        return True\n"
            ),
            "solution": (
                "class UnionFind:\n"
                "    def __init__(self, n: int) -> None:\n        self.parent = list(range(n))\n"
                "    def find(self, x: int) -> int:\n"
                "        while self.parent[x] != x:\n"
                "            self.parent[x] = self.parent[self.parent[x]]\n"
                "            x = self.parent[x]\n"
                "        return x\n"
                "    def union(self, a: int, b: int) -> bool:\n"
                "        ra, rb = self.find(a), self.find(b)\n"
                "        if ra == rb:\n            return False\n"
                "        self.parent[ra] = rb\n        return True\n"
            ),
            "test_name": "test_dsu.py",
            "test": (
                "import unittest\nfrom dsu import UnionFind\n"
                "class T(unittest.TestCase):\n"
                "    def test_chain(self):\n"
                "        uf = UnionFind(5)\n        uf.union(0, 1); uf.union(1, 2); uf.union(2, 3)\n"
                "        self.assertEqual(uf.find(0), uf.find(3))\n"
                "        self.assertFalse(uf.union(0, 3))\n"
                "        self.assertNotEqual(uf.find(0), uf.find(4))\n"
            ),
            "objective": "Fix UnionFind.find in dsu.py to traverse to the root with path compression.",
        },
        {
            "name": "train-ds-bimap",
            "category": "data-structures",
            "source": "bimap.py",
            "broken": (
                "class BiMap:\n"
                "    def __init__(self) -> None:\n        self.fwd: dict[str, int] = {}\n        self.rev: dict[int, str] = {}\n"
                "    def put(self, k: str, v: int) -> None:\n"
                "        self.fwd[k] = v\n        self.rev[v] = k\n"
                "    def get_key(self, v: int) -> str | None:\n        return self.rev.get(v)\n"
                "    def get_val(self, k: str) -> int | None:\n        return self.fwd.get(k)\n"
            ),
            "solution": (
                "class BiMap:\n"
                "    def __init__(self) -> None:\n        self.fwd: dict[str, int] = {}\n        self.rev: dict[int, str] = {}\n"
                "    def put(self, k: str, v: int) -> None:\n"
                "        if k in self.fwd:\n            del self.rev[self.fwd[k]]\n"
                "        if v in self.rev:\n            del self.fwd[self.rev[v]]\n"
                "        self.fwd[k] = v\n        self.rev[v] = k\n"
                "    def get_key(self, v: int) -> str | None:\n        return self.rev.get(v)\n"
                "    def get_val(self, k: str) -> int | None:\n        return self.fwd.get(k)\n"
            ),
            "test_name": "test_bimap.py",
            "test": (
                "import unittest\nfrom bimap import BiMap\n"
                "class T(unittest.TestCase):\n"
                "    def test_overwrite(self):\n"
                "        bm = BiMap()\n        bm.put('a', 1); bm.put('a', 2)\n"
                "        self.assertIsNone(bm.get_key(1))\n        bm.put('b', 2)\n"
                "        self.assertIsNone(bm.get_val('a'))\n        self.assertEqual(bm.get_key(2), 'b')\n"
            ),
            "objective": "Fix BiMap.put in bimap.py so overwriting an existing key or value removes stale reverse/forward entries.",
        },
        {
            "name": "train-ds-trie-prefix-count",
            "category": "data-structures",
            "source": "trie.py",
            "broken": (
                "class PrefixTrie:\n"
                "    def __init__(self) -> None:\n        self.root: dict[str, object] = {}\n"
                "    def insert(self, word: str) -> None:\n"
                "        node = self.root\n"
                "        for ch in word:\n            node = node.setdefault(ch, {})  # type: ignore\n"
                "    def count_prefix(self, prefix: str) -> int:\n        return 0\n"
            ),
            "solution": (
                "class PrefixTrie:\n"
                "    def __init__(self) -> None:\n        self.children: dict[str, PrefixTrie] = {}\n        self.count = 0\n"
                "    def insert(self, word: str) -> None:\n"
                "        node = self\n"
                "        for ch in word:\n"
                "            if ch not in node.children:\n                node.children[ch] = PrefixTrie()\n"
                "            node = node.children[ch]\n            node.count += 1\n"
                "    def count_prefix(self, prefix: str) -> int:\n"
                "        node = self\n"
                "        for ch in prefix:\n"
                "            if ch not in node.children:\n                return 0\n"
                "            node = node.children[ch]\n"
                "        return node.count\n"
            ),
            "test_name": "test_trie.py",
            "test": (
                "import unittest\nfrom trie import PrefixTrie\n"
                "class T(unittest.TestCase):\n"
                "    def test_counts(self):\n"
                "        t = PrefixTrie()\n        for w in ('apple', 'app', 'apricot', 'banana'):\n            t.insert(w)\n"
                "        self.assertEqual(t.count_prefix('ap'), 3)\n"
                "        self.assertEqual(t.count_prefix('app'), 2)\n"
                "        self.assertEqual(t.count_prefix('cat'), 0)\n"
            ),
            "objective": "Fix PrefixTrie in trie.py so count_prefix returns the number of inserted words starting with prefix.",
        },
        {
            "name": "train-ds-balanced-brackets",
            "category": "data-structures",
            "source": "brackets.py",
            "broken": (
                "def is_balanced(expr: str) -> bool:\n"
                "    depth = 0\n"
                "    for ch in expr:\n"
                "        if ch in '([{':\n            depth += 1\n"
                "        elif ch in ')]}':\n            depth -= 1\n"
                "    return depth == 0\n"
            ),
            "solution": (
                "def is_balanced(expr: str) -> bool:\n"
                "    pairs = {')': '(', ']': '[', '}': '{'}\n"
                "    stack: list[str] = []\n"
                "    for ch in expr:\n"
                "        if ch in '([{':\n            stack.append(ch)\n"
                "        elif ch in pairs:\n"
                "            if not stack or stack.pop() != pairs[ch]:\n                return False\n"
                "    return not stack\n"
            ),
            "test_name": "test_brackets.py",
            "test": (
                "import unittest\nfrom brackets import is_balanced\n"
                "class T(unittest.TestCase):\n"
                "    def test_nested(self):\n"
                "        self.assertTrue(is_balanced('({[]})'))\n"
                "        self.assertFalse(is_balanced('([)]'))\n"
                "        self.assertFalse(is_balanced(')('))\n"
            ),
            "objective": "Fix is_balanced in brackets.py using a stack to enforce proper bracket type matching and nesting order.",
        },
        {
            "name": "train-ds-sparse-dot",
            "category": "data-structures",
            "source": "sparse.py",
            "broken": (
                "def dot_product(a: dict[int, float], b: dict[int, float]) -> float:\n"
                "    return sum(a[k] + b[k] for k in a if k in b)\n"
            ),
            "solution": (
                "def dot_product(a: dict[int, float], b: dict[int, float]) -> float:\n"
                "    small, large = (a, b) if len(a) <= len(b) else (b, a)\n"
                "    return sum(v * large[k] for k, v in small.items() if k in large)\n"
            ),
            "test_name": "test_sparse.py",
            "test": (
                "import unittest\nfrom sparse import dot_product\n"
                "class T(unittest.TestCase):\n"
                "    def test_dot(self):\n"
                "        self.assertAlmostEqual(dot_product({0: 2.0, 5: 3.0}, {5: 4.0, 9: 1.0}), 12.0)\n"
                "        self.assertEqual(dot_product({}, {1: 2.0}), 0.0)\n"
            ),
            "objective": "Fix dot_product in sparse.py to multiply matching sparse vector coordinates instead of adding them.",
        },
        {
            "name": "train-ds-top-k-freq",
            "category": "data-structures",
            "source": "topk.py",
            "broken": (
                "from collections import Counter\n\n"
                "def top_k_words(words: list[str], k: int) -> list[str]:\n"
                "    counts = Counter(words)\n"
                "    return sorted(counts)[:k]\n"
            ),
            "solution": (
                "from collections import Counter\n\n"
                "def top_k_words(words: list[str], k: int) -> list[str]:\n"
                "    if k <= 0:\n        return []\n"
                "    counts = Counter(words)\n"
                "    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))\n"
                "    return [word for word, _ in ordered[:k]]\n"
            ),
            "test_name": "test_topk.py",
            "test": (
                "import unittest\nfrom topk import top_k_words\n"
                "class T(unittest.TestCase):\n"
                "    def test_order(self):\n"
                "        self.assertEqual(top_k_words(['b', 'a', 'b', 'c', 'a', 'b'], 2), ['b', 'a'])\n"
                "        self.assertEqual(top_k_words(['z', 'a'], 1), ['a'])\n"
                "        self.assertEqual(top_k_words(['x'], 0), [])\n"
            ),
            "objective": "Fix top_k_words in topk.py to sort by descending frequency with alphabetical tie-breaking.",
        },
        {
            "name": "train-ds-bfs-shortest-path",
            "category": "data-structures",
            "source": "graph_bfs.py",
            "broken": (
                "def shortest_hops(adj: dict[str, list[str]], src: str, dst: str) -> int:\n"
                "    return 0 if src == dst else -1\n"
            ),
            "solution": (
                "from collections import deque\n\n"
                "def shortest_hops(adj: dict[str, list[str]], src: str, dst: str) -> int:\n"
                "    if src == dst:\n        return 0\n"
                "    seen = {src}\n"
                "    q: deque[tuple[str, int]] = deque([(src, 0)])\n"
                "    while q:\n"
                "        node, dist = q.popleft()\n"
                "        for nxt in adj.get(node, []):\n"
                "            if nxt == dst:\n                return dist + 1\n"
                "            if nxt not in seen:\n                seen.add(nxt)\n                q.append((nxt, dist + 1))\n"
                "    return -1\n"
            ),
            "test_name": "test_graph_bfs.py",
            "test": (
                "import unittest\nfrom graph_bfs import shortest_hops\n"
                "class T(unittest.TestCase):\n"
                "    def test_bfs(self):\n"
                "        g = {'a': ['b', 'c'], 'b': ['d'], 'c': ['d', 'e'], 'e': ['f']}\n"
                "        self.assertEqual(shortest_hops(g, 'a', 'f'), 3)\n"
                "        self.assertEqual(shortest_hops(g, 'a', 'd'), 2)\n"
                "        self.assertEqual(shortest_hops(g, 'f', 'a'), -1)\n"
            ),
            "objective": "Fix shortest_hops in graph_bfs.py using BFS to return the minimum edge count from src to dst or -1.",
        },
        {
            "name": "train-ds-range-sum-prefix",
            "category": "data-structures",
            "source": "prefix_sum.py",
            "broken": (
                "class RangeSum:\n"
                "    def __init__(self, nums: list[int]) -> None:\n        self._nums = nums\n"
                "    def query(self, left: int, right: int) -> int:\n        return sum(self._nums[left:right])\n"
            ),
            "solution": (
                "class RangeSum:\n"
                "    def __init__(self, nums: list[int]) -> None:\n"
                "        self._prefix = [0]\n"
                "        for val in nums:\n            self._prefix.append(self._prefix[-1] + val)\n"
                "    def query(self, left: int, right: int) -> int:\n"
                "        if left < 0 or right >= len(self._prefix) - 1 or left > right:\n"
                "            raise IndexError('invalid range')\n"
                "        return self._prefix[right + 1] - self._prefix[left]\n"
            ),
            "test_name": "test_prefix_sum.py",
            "test": (
                "import unittest\nfrom prefix_sum import RangeSum\n"
                "class T(unittest.TestCase):\n"
                "    def test_inclusive(self):\n"
                "        rs = RangeSum([3, 1, 4, 1, 5])\n"
                "        self.assertEqual(rs.query(1, 3), 6)\n"
                "        self.assertEqual(rs.query(0, 4), 14)\n"
                "        with self.assertRaises(IndexError):\n            rs.query(3, 2)\n"
            ),
            "objective": "Fix RangeSum in prefix_sum.py so query(left, right) is inclusive on both ends using prefix sums and validates bounds.",
        },
        {
            "name": "train-ds-min-heap-kth",
            "category": "data-structures",
            "source": "kth_largest.py",
            "broken": (
                "import heapq\n\n"
                "def kth_largest(nums: list[int], k: int) -> int:\n"
                "    return heapq.nsmallest(k, nums)[-1]\n"
            ),
            "solution": (
                "import heapq\n\n"
                "def kth_largest(nums: list[int], k: int) -> int:\n"
                "    if not 1 <= k <= len(nums):\n        raise ValueError('k out of range')\n"
                "    return heapq.nlargest(k, nums)[-1]\n"
            ),
            "test_name": "test_kth_largest.py",
            "test": (
                "import unittest\nfrom kth_largest import kth_largest\n"
                "class T(unittest.TestCase):\n"
                "    def test_kth(self):\n"
                "        self.assertEqual(kth_largest([3, 2, 1, 5, 6, 4], 2), 5)\n"
                "        self.assertEqual(kth_largest([9, 9, 8], 2), 9)\n"
                "        with self.assertRaises(ValueError):\n            kth_largest([1], 2)\n"
            ),
            "objective": "Fix kth_largest in kth_largest.py to return the k-th largest element and validate 1 <= k <= len(nums).",
        },
        {
            "name": "train-ds-bitset-flags",
            "category": "data-structures",
            "source": "bitset.py",
            "broken": (
                "class BitSet:\n"
                "    def __init__(self) -> None:\n        self._mask = 0\n"
                "    def add(self, idx: int) -> None:\n        self._mask |= idx\n"
                "    def remove(self, idx: int) -> None:\n        self._mask &= ~idx\n"
                "    def contains(self, idx: int) -> bool:\n        return bool(self._mask & idx)\n"
            ),
            "solution": (
                "class BitSet:\n"
                "    def __init__(self) -> None:\n        self._mask = 0\n"
                "    def add(self, idx: int) -> None:\n        self._mask |= 1 << idx\n"
                "    def remove(self, idx: int) -> None:\n        self._mask &= ~(1 << idx)\n"
                "    def contains(self, idx: int) -> bool:\n        return bool(self._mask & (1 << idx))\n"
            ),
            "test_name": "test_bitset.py",
            "test": (
                "import unittest\nfrom bitset import BitSet\n"
                "class T(unittest.TestCase):\n"
                "    def test_bits(self):\n"
                "        bs = BitSet()\n        bs.add(0); bs.add(3)\n"
                "        self.assertTrue(bs.contains(0))\n        self.assertTrue(bs.contains(3))\n"
                "        self.assertFalse(bs.contains(2))\n        bs.remove(3)\n"
                "        self.assertFalse(bs.contains(3))\n"
            ),
            "objective": "Fix BitSet in bitset.py to shift bit positions using (1 << idx) instead of raw integer bitmasks.",
        },
        {
            "name": "train-ds-fifo-queue-two-stacks",
            "category": "data-structures",
            "source": "stack_queue.py",
            "broken": (
                "class StackQueue:\n"
                "    def __init__(self) -> None:\n        self._in: list[int] = []\n"
                "    def enqueue(self, x: int) -> None:\n        self._in.append(x)\n"
                "    def dequeue(self) -> int:\n        return self._in.pop()\n"
            ),
            "solution": (
                "class StackQueue:\n"
                "    def __init__(self) -> None:\n        self._in: list[int] = []\n        self._out: list[int] = []\n"
                "    def enqueue(self, x: int) -> None:\n        self._in.append(x)\n"
                "    def dequeue(self) -> int:\n"
                "        if not self._out:\n"
                "            while self._in:\n                self._out.append(self._in.pop())\n"
                "        if not self._out:\n            raise IndexError('empty queue')\n"
                "        return self._out.pop()\n"
            ),
            "test_name": "test_stack_queue.py",
            "test": (
                "import unittest\nfrom stack_queue import StackQueue\n"
                "class T(unittest.TestCase):\n"
                "    def test_fifo(self):\n"
                "        q = StackQueue()\n        q.enqueue(1); q.enqueue(2); q.enqueue(3)\n"
                "        self.assertEqual(q.dequeue(), 1)\n        q.enqueue(4)\n"
                "        self.assertEqual([q.dequeue(), q.dequeue(), q.dequeue()], [2, 3, 4])\n"
            ),
            "objective": "Fix StackQueue in stack_queue.py to return items in FIFO order using two stacks.",
        },
        {
            "name": "train-ds-linked-list-reverse",
            "category": "data-structures",
            "source": "slist.py",
            "broken": (
                "from dataclasses import dataclass\n\n"
                "@dataclass\nclass Node:\n    val: int\n    nxt: 'Node | None' = None\n\n"
                "def reverse_list(head: Node | None) -> Node | None:\n    return head\n"
            ),
            "solution": (
                "from dataclasses import dataclass\n\n"
                "@dataclass\nclass Node:\n    val: int\n    nxt: 'Node | None' = None\n\n"
                "def reverse_list(head: Node | None) -> Node | None:\n"
                "    prev: Node | None = None\n    cur = head\n"
                "    while cur is not None:\n"
                "        nxt = cur.nxt\n        cur.nxt = prev\n        prev = cur\n        cur = nxt\n"
                "    return prev\n"
            ),
            "test_name": "test_slist.py",
            "test": (
                "import unittest\nfrom slist import Node, reverse_list\n"
                "class T(unittest.TestCase):\n"
                "    def test_rev(self):\n"
                "        h = Node(1, Node(2, Node(3)))\n        r = reverse_list(h)\n"
                "        vals = []\n"
                "        while r:\n            vals.append(r.val); r = r.nxt\n"
                "        self.assertEqual(vals, [3, 2, 1])\n"
            ),
            "objective": "Fix reverse_list in slist.py to reverse a singly linked list in place and return the new head.",
        },
        {
            "name": "train-ds-dedup-preserve-order",
            "category": "data-structures",
            "source": "dedup.py",
            "broken": "def unique_ordered(items: list[str]) -> list[str]:\n    return list(set(items))\n",
            "solution": (
                "def unique_ordered(items: list[str]) -> list[str]:\n"
                "    seen: set[str] = set()\n    out: list[str] = []\n"
                "    for item in items:\n"
                "        if item not in seen:\n            seen.add(item)\n            out.append(item)\n"
                "    return out\n"
            ),
            "test_name": "test_dedup.py",
            "test": (
                "import unittest\nfrom dedup import unique_ordered\n"
                "class T(unittest.TestCase):\n"
                "    def test_order(self):\n"
                "        self.assertEqual(unique_ordered(['z', 'a', 'z', 'm', 'a', 'b']), ['z', 'a', 'm', 'b'])\n"
            ),
            "objective": "Fix unique_ordered in dedup.py to remove duplicates while strictly preserving first-seen order.",
        },
    ]


def _build_concurrency_systems_tasks() -> list[dict[str, Any]]:
    """14 distinct concurrency & systems engineering tasks."""
    return [
        {
            "name": "train-sys-circuit-breaker",
            "category": "concurrency-systems",
            "source": "breaker.py",
            "broken": (
                "class CircuitBreaker:\n"
                "    def __init__(self, threshold: int, cooldown: float) -> None:\n"
                "        self.threshold = threshold\n        self.cooldown = cooldown\n"
                "        self.failures = 0\n        self.opened_at: float | None = None\n"
                "    def record_failure(self, now: float) -> None:\n        self.failures += 1\n"
                "    def record_success(self) -> None:\n        self.failures = 0\n"
                "    def can_attempt(self, now: float) -> bool:\n        return True\n"
            ),
            "solution": (
                "class CircuitBreaker:\n"
                "    def __init__(self, threshold: int, cooldown: float) -> None:\n"
                "        self.threshold = threshold\n        self.cooldown = cooldown\n"
                "        self.failures = 0\n        self.opened_at: float | None = None\n"
                "    def record_failure(self, now: float) -> None:\n"
                "        self.failures += 1\n"
                "        if self.failures >= self.threshold:\n            self.opened_at = now\n"
                "    def record_success(self) -> None:\n"
                "        self.failures = 0\n        self.opened_at = None\n"
                "    def can_attempt(self, now: float) -> bool:\n"
                "        if self.opened_at is None:\n            return True\n"
                "        return now - self.opened_at >= self.cooldown\n"
            ),
            "test_name": "test_breaker.py",
            "test": (
                "import unittest\nfrom breaker import CircuitBreaker\n"
                "class T(unittest.TestCase):\n"
                "    def test_trip_and_recover(self):\n"
                "        cb = CircuitBreaker(threshold=2, cooldown=10.0)\n"
                "        cb.record_failure(1.0)\n        self.assertTrue(cb.can_attempt(1.0))\n"
                "        cb.record_failure(2.0)\n        self.assertFalse(cb.can_attempt(5.0))\n"
                "        self.assertTrue(cb.can_attempt(12.0))\n        cb.record_success()\n"
                "        self.assertTrue(cb.can_attempt(12.5))\n"
            ),
            "objective": "Fix CircuitBreaker in breaker.py to open once failures reach threshold, block until cooldown elapses, and reset on success.",
        },
        {
            "name": "train-sys-idempotency-store",
            "category": "concurrency-systems",
            "source": "idempotent.py",
            "broken": (
                "class IdempotencyStore:\n"
                "    def __init__(self) -> None:\n        self._seen: dict[str, str] = {}\n"
                "    def execute(self, key: str, value: str) -> tuple[str, bool]:\n"
                "        self._seen[key] = value\n        return value, False\n"
            ),
            "solution": (
                "class IdempotencyStore:\n"
                "    def __init__(self) -> None:\n        self._seen: dict[str, str] = {}\n"
                "    def execute(self, key: str, value: str) -> tuple[str, bool]:\n"
                "        if key in self._seen:\n            return self._seen[key], True\n"
                "        self._seen[key] = value\n        return value, False\n"
            ),
            "test_name": "test_idempotent.py",
            "test": (
                "import unittest\nfrom idempotent import IdempotencyStore\n"
                "class T(unittest.TestCase):\n"
                "    def test_replay(self):\n"
                "        st = IdempotencyStore()\n"
                "        self.assertEqual(st.execute('k1', 'first'), ('first', False))\n"
                "        self.assertEqual(st.execute('k1', 'second'), ('first', True))\n"
            ),
            "objective": "Fix IdempotencyStore.execute in idempotent.py to return the cached original value and True on duplicate keys.",
        },
        {
            "name": "train-sys-quorum-check",
            "category": "concurrency-systems",
            "source": "quorum.py",
            "broken": "def has_quorum(healthy: int, total: int) -> bool:\n    return healthy >= total // 2\n",
            "solution": (
                "def has_quorum(healthy: int, total: int) -> bool:\n"
                "    if total <= 0 or healthy < 0 or healthy > total:\n        raise ValueError('invalid counts')\n"
                "    return healthy > total // 2\n"
            ),
            "test_name": "test_quorum.py",
            "test": (
                "import unittest\nfrom quorum import has_quorum\n"
                "class T(unittest.TestCase):\n"
                "    def test_strict_majority(self):\n"
                "        self.assertFalse(has_quorum(2, 4))\n        self.assertTrue(has_quorum(3, 4))\n"
                "        self.assertTrue(has_quorum(2, 3))\n        self.assertFalse(has_quorum(1, 3))\n"
            ),
            "objective": "Fix has_quorum in quorum.py to require a strict majority (healthy > total // 2) and validate counts.",
        },
        {
            "name": "train-sys-lease-manager",
            "category": "concurrency-systems",
            "source": "lease.py",
            "broken": (
                "class LeaseManager:\n"
                "    def __init__(self) -> None:\n        self._leases: dict[str, tuple[str, float]] = {}\n"
                "    def acquire(self, resource: str, owner: str, now: float, ttl: float) -> bool:\n"
                "        self._leases[resource] = (owner, now + ttl)\n        return True\n"
            ),
            "solution": (
                "class LeaseManager:\n"
                "    def __init__(self) -> None:\n        self._leases: dict[str, tuple[str, float]] = {}\n"
                "    def acquire(self, resource: str, owner: str, now: float, ttl: float) -> bool:\n"
                "        existing = self._leases.get(resource)\n"
                "        if existing is not None and existing[1] > now and existing[0] != owner:\n"
                "            return False\n"
                "        self._leases[resource] = (owner, now + ttl)\n        return True\n"
            ),
            "test_name": "test_lease.py",
            "test": (
                "import unittest\nfrom lease import LeaseManager\n"
                "class T(unittest.TestCase):\n"
                "    def test_exclusion_and_expiry(self):\n"
                "        lm = LeaseManager()\n"
                "        self.assertTrue(lm.acquire('db', 'w1', 0.0, 5.0))\n"
                "        self.assertFalse(lm.acquire('db', 'w2', 3.0, 5.0))\n"
                "        self.assertTrue(lm.acquire('db', 'w1', 3.0, 5.0))\n"
                "        self.assertTrue(lm.acquire('db', 'w2', 8.0, 5.0))\n"
            ),
            "objective": "Fix LeaseManager.acquire in lease.py so active leases owned by another worker are denied until expired.",
        },
        {
            "name": "train-sys-event-bus",
            "category": "concurrency-systems",
            "source": "event_bus.py",
            "broken": (
                "from collections.abc import Callable\n\n"
                "class EventBus:\n"
                "    def __init__(self) -> None:\n        self._subs: dict[str, list[Callable[[str], None]]] = {}\n"
                "    def subscribe(self, topic: str, fn: Callable[[str], None]) -> None:\n"
                "        self._subs.setdefault(topic, []).append(fn)\n"
                "    def unsubscribe(self, topic: str, fn: Callable[[str], None]) -> None:\n        pass\n"
                "    def publish(self, topic: str, payload: str) -> None:\n"
                "        for fn in self._subs.get(topic, []):\n            fn(payload)\n"
            ),
            "solution": (
                "from collections.abc import Callable\n\n"
                "class EventBus:\n"
                "    def __init__(self) -> None:\n        self._subs: dict[str, list[Callable[[str], None]]] = {}\n"
                "    def subscribe(self, topic: str, fn: Callable[[str], None]) -> None:\n"
                "        self._subs.setdefault(topic, []).append(fn)\n"
                "    def unsubscribe(self, topic: str, fn: Callable[[str], None]) -> None:\n"
                "        subs = self._subs.get(topic, [])\n"
                "        self._subs[topic] = [cb for cb in subs if cb is not fn]\n"
                "    def publish(self, topic: str, payload: str) -> None:\n"
                "        for fn in list(self._subs.get(topic, [])):\n            fn(payload)\n"
            ),
            "test_name": "test_event_bus.py",
            "test": (
                "import unittest\nfrom event_bus import EventBus\n"
                "class T(unittest.TestCase):\n"
                "    def test_unsub(self):\n"
                "        bus = EventBus()\n        seen = []\n"
                "        def cb(msg): seen.append(msg)\n"
                "        bus.subscribe('jobs', cb)\n        bus.publish('jobs', 'a')\n"
                "        bus.unsubscribe('jobs', cb)\n        bus.publish('jobs', 'b')\n"
                "        self.assertEqual(seen, ['a'])\n"
            ),
            "objective": "Fix EventBus in event_bus.py so unsubscribe removes the callback and publish iterates over a safe snapshot.",
        },
        {
            "name": "train-sys-thread-counter",
            "category": "concurrency-systems",
            "source": "counter_sync.py",
            "broken": (
                "class MetricCounter:\n"
                "    def __init__(self) -> None:\n        self._counts: dict[str, int] = {}\n"
                "    def inc(self, name: str, delta: int = 1) -> int:\n"
                "        self._counts[name] = self._counts.get(name, 0) + delta\n        return self._counts[name]\n"
                "    def snapshot(self) -> dict[str, int]:\n        return self._counts\n"
            ),
            "solution": (
                "import threading\n\n"
                "class MetricCounter:\n"
                "    def __init__(self) -> None:\n"
                "        self._lock = threading.Lock()\n        self._counts: dict[str, int] = {}\n"
                "    def inc(self, name: str, delta: int = 1) -> int:\n"
                "        with self._lock:\n"
                "            self._counts[name] = self._counts.get(name, 0) + delta\n            return self._counts[name]\n"
                "    def snapshot(self) -> dict[str, int]:\n"
                "        with self._lock:\n            return dict(self._counts)\n"
            ),
            "test_name": "test_counter_sync.py",
            "test": (
                "import threading, unittest\nfrom counter_sync import MetricCounter\n"
                "class T(unittest.TestCase):\n"
                "    def test_snapshot_copy(self):\n"
                "        c = MetricCounter()\n        c.inc('hits', 2)\n        snap = c.snapshot()\n"
                "        snap['hits'] = 999\n        self.assertEqual(c.snapshot()['hits'], 2)\n"
                "        threads = [threading.Thread(target=lambda: [c.inc('t') for _ in range(50)]) for _ in range(4)]\n"
                "        for t in threads: t.start()\n        for t in threads: t.join()\n"
                "        self.assertEqual(c.snapshot()['t'], 200)\n"
            ),
            "objective": "Fix MetricCounter in counter_sync.py to synchronize mutations with threading.Lock and return a defensive copy from snapshot().",
        },
        {
            "name": "train-sys-batch-flusher",
            "category": "concurrency-systems",
            "source": "batcher.py",
            "broken": (
                "class BatchAccumulator:\n"
                "    def __init__(self, max_size: int) -> None:\n        self.max_size = max_size\n        self._buf: list[str] = []\n"
                "    def add(self, item: str) -> list[str] | None:\n"
                "        self._buf.append(item)\n"
                "        if len(self._buf) > self.max_size:\n            batch = self._buf\n            self._buf = []\n            return batch\n"
                "        return None\n"
                "    def flush(self) -> list[str]:\n        return self._buf\n"
            ),
            "solution": (
                "class BatchAccumulator:\n"
                "    def __init__(self, max_size: int) -> None:\n        self.max_size = max_size\n        self._buf: list[str] = []\n"
                "    def add(self, item: str) -> list[str] | None:\n"
                "        self._buf.append(item)\n"
                "        if len(self._buf) >= self.max_size:\n            batch = self._buf\n            self._buf = []\n            return batch\n"
                "        return None\n"
                "    def flush(self) -> list[str]:\n"
                "        batch = self._buf\n        self._buf = []\n        return batch\n"
            ),
            "test_name": "test_batcher.py",
            "test": (
                "import unittest\nfrom batcher import BatchAccumulator\n"
                "class T(unittest.TestCase):\n"
                "    def test_batch(self):\n"
                "        b = BatchAccumulator(2)\n"
                "        self.assertIsNone(b.add('x'))\n        self.assertEqual(b.add('y'), ['x', 'y'])\n"
                "        b.add('z')\n        self.assertEqual(b.flush(), ['z'])\n        self.assertEqual(b.flush(), [])\n"
            ),
            "objective": "Fix BatchAccumulator in batcher.py to emit when buffer reaches max_size and clear the buffer on flush().",
        },
        {
            "name": "train-sys-priority-scheduler",
            "category": "concurrency-systems",
            "source": "scheduler.py",
            "broken": (
                "import heapq\n\n"
                "class PriorityScheduler:\n"
                "    def __init__(self) -> None:\n        self._heap: list[tuple[int, str]] = []\n"
                "    def push(self, priority: int, job: str) -> None:\n        heapq.heappush(self._heap, (priority, job))\n"
                "    def pop(self) -> str:\n        return heapq.heappop(self._heap)[1]\n"
            ),
            "solution": (
                "import heapq\n\n"
                "class PriorityScheduler:\n"
                "    def __init__(self) -> None:\n        self._heap: list[tuple[int, int, str]] = []\n        self._seq = 0\n"
                "    def push(self, priority: int, job: str) -> None:\n"
                "        self._seq += 1\n        heapq.heappush(self._heap, (-priority, self._seq, job))\n"
                "    def pop(self) -> str:\n        return heapq.heappop(self._heap)[2]\n"
            ),
            "test_name": "test_scheduler.py",
            "test": (
                "import unittest\nfrom scheduler import PriorityScheduler\n"
                "class T(unittest.TestCase):\n"
                "    def test_highest_first_fifo(self):\n"
                "        ps = PriorityScheduler()\n"
                "        ps.push(1, 'low'); ps.push(5, 'high1'); ps.push(5, 'high2')\n"
                "        self.assertEqual([ps.pop(), ps.pop(), ps.pop()], ['high1', 'high2', 'low'])\n"
            ),
            "objective": "Fix PriorityScheduler in scheduler.py to pop highest numeric priority first with FIFO tie-breaking.",
        },
        {
            "name": "train-sys-fixed-window-quota",
            "category": "concurrency-systems",
            "source": "quota.py",
            "broken": (
                "class FixedWindowQuota:\n"
                "    def __init__(self, limit: int, window_sec: int) -> None:\n"
                "        self.limit = limit\n        self.window_sec = window_sec\n        self._count = 0\n"
                "    def consume(self, now: int) -> bool:\n"
                "        if self._count >= self.limit:\n            return False\n"
                "        self._count += 1\n        return True\n"
            ),
            "solution": (
                "class FixedWindowQuota:\n"
                "    def __init__(self, limit: int, window_sec: int) -> None:\n"
                "        self.limit = limit\n        self.window_sec = window_sec\n"
                "        self._bucket: int | None = None\n        self._count = 0\n"
                "    def consume(self, now: int) -> bool:\n"
                "        bucket = now // self.window_sec\n"
                "        if bucket != self._bucket:\n            self._bucket = bucket\n            self._count = 0\n"
                "        if self._count >= self.limit:\n            return False\n"
                "        self._count += 1\n        return True\n"
            ),
            "test_name": "test_quota.py",
            "test": (
                "import unittest\nfrom quota import FixedWindowQuota\n"
                "class T(unittest.TestCase):\n"
                "    def test_reset_on_bucket(self):\n"
                "        q = FixedWindowQuota(limit=2, window_sec=60)\n"
                "        self.assertTrue(q.consume(10)); self.assertTrue(q.consume(20))\n"
                "        self.assertFalse(q.consume(59)); self.assertTrue(q.consume(60))\n"
            ),
            "objective": "Fix FixedWindowQuota.consume in quota.py to reset the counter whenever now enters a new window_sec bucket.",
        },
        {
            "name": "train-sys-pool-checkout",
            "category": "concurrency-systems",
            "source": "pool.py",
            "broken": (
                "class ResourcePool:\n"
                "    def __init__(self, items: list[str]) -> None:\n        self._free = list(items)\n"
                "    def checkout(self) -> str:\n        return self._free.pop()\n"
                "    def checkin(self, item: str) -> None:\n        self._free.append(item)\n"
            ),
            "solution": (
                "class ResourcePool:\n"
                "    def __init__(self, items: list[str]) -> None:\n"
                "        self._free = list(items)\n        self._in_use: set[str] = set()\n"
                "    def checkout(self) -> str:\n"
                "        if not self._free:\n            raise RuntimeError('pool exhausted')\n"
                "        item = self._free.pop()\n        self._in_use.add(item)\n        return item\n"
                "    def checkin(self, item: str) -> None:\n"
                "        if item not in self._in_use:\n            raise ValueError('item not checked out')\n"
                "        self._in_use.remove(item)\n        self._free.append(item)\n"
            ),
            "test_name": "test_pool.py",
            "test": (
                "import unittest\nfrom pool import ResourcePool\n"
                "class T(unittest.TestCase):\n"
                "    def test_double_checkin_rejected(self):\n"
                "        p = ResourcePool(['c1'])\n        item = p.checkout()\n"
                "        with self.assertRaises(RuntimeError):\n            p.checkout()\n"
                "        p.checkin(item)\n"
                "        with self.assertRaises(ValueError):\n            p.checkin(item)\n"
            ),
            "objective": "Fix ResourcePool in pool.py to track checked-out items, reject double check-ins with ValueError, and raise RuntimeError when empty.",
        },
        {
            "name": "train-sys-retry-policy",
            "category": "concurrency-systems",
            "source": "retry_policy.py",
            "broken": (
                "def should_retry(status_code: int, attempt: int, max_attempts: int) -> bool:\n"
                "    return status_code >= 400 and attempt <= max_attempts\n"
            ),
            "solution": (
                "RETRYABLE = {408, 429, 500, 502, 503, 504}\n\n"
                "def should_retry(status_code: int, attempt: int, max_attempts: int) -> bool:\n"
                "    return status_code in RETRYABLE and attempt < max_attempts\n"
            ),
            "test_name": "test_retry_policy.py",
            "test": (
                "import unittest\nfrom retry_policy import should_retry\n"
                "class T(unittest.TestCase):\n"
                "    def test_codes(self):\n"
                "        self.assertTrue(should_retry(503, 1, 3))\n        self.assertTrue(should_retry(429, 2, 3))\n"
                "        self.assertFalse(should_retry(400, 1, 3))\n        self.assertFalse(should_retry(503, 3, 3))\n"
            ),
            "objective": "Fix should_retry in retry_policy.py to retry only transient HTTP codes (408, 429, 500, 502, 503, 504) while attempt < max_attempts.",
        },
        {
            "name": "train-sys-version-cas",
            "category": "concurrency-systems",
            "source": "cas_store.py",
            "broken": (
                "class VersionedStore:\n"
                "    def __init__(self) -> None:\n        self._data: dict[str, tuple[int, str]] = {}\n"
                "    def compare_and_swap(self, key: str, expected_version: int, value: str) -> int:\n"
                "        self._data[key] = (expected_version + 1, value)\n        return expected_version + 1\n"
            ),
            "solution": (
                "class VersionedStore:\n"
                "    def __init__(self) -> None:\n        self._data: dict[str, tuple[int, str]] = {}\n"
                "    def compare_and_swap(self, key: str, expected_version: int, value: str) -> int:\n"
                "        current_version = self._data[key][0] if key in self._data else 0\n"
                "        if current_version != expected_version:\n            raise ValueError('version conflict')\n"
                "        new_version = current_version + 1\n"
                "        self._data[key] = (new_version, value)\n        return new_version\n"
            ),
            "test_name": "test_cas_store.py",
            "test": (
                "import unittest\nfrom cas_store import VersionedStore\n"
                "class T(unittest.TestCase):\n"
                "    def test_cas(self):\n"
                "        st = VersionedStore()\n        self.assertEqual(st.compare_and_swap('k', 0, 'v1'), 1)\n"
                "        with self.assertRaises(ValueError):\n            st.compare_and_swap('k', 0, 'stale')\n"
                "        self.assertEqual(st.compare_and_swap('k', 1, 'v2'), 2)\n"
            ),
            "objective": "Fix VersionedStore.compare_and_swap in cas_store.py to reject stale expected_version with ValueError.",
        },
        {
            "name": "train-sys-health-tracker",
            "category": "concurrency-systems",
            "source": "health.py",
            "broken": (
                "def overall_status(statuses: dict[str, str]) -> str:\n"
                "    return 'ok' if any(v == 'ok' for v in statuses.values()) else 'down'\n"
            ),
            "solution": (
                "def overall_status(statuses: dict[str, str]) -> str:\n"
                "    if not statuses:\n        return 'unknown'\n"
                "    vals = set(statuses.values())\n"
                "    if 'down' in vals:\n        return 'down'\n"
                "    if 'degraded' in vals:\n        return 'degraded'\n"
                "    return 'ok'\n"
            ),
            "test_name": "test_health.py",
            "test": (
                "import unittest\nfrom health import overall_status\n"
                "class T(unittest.TestCase):\n"
                "    def test_precedence(self):\n"
                "        self.assertEqual(overall_status({'db': 'ok', 'cache': 'down'}), 'down')\n"
                "        self.assertEqual(overall_status({'db': 'ok', 'cache': 'degraded'}), 'degraded')\n"
                "        self.assertEqual(overall_status({'db': 'ok'}), 'ok')\n"
                "        self.assertEqual(overall_status({}), 'unknown')\n"
            ),
            "objective": "Fix overall_status in health.py so severity precedence is down > degraded > ok, returning unknown when empty.",
        },
        {
            "name": "train-sys-backoff-cap",
            "category": "concurrency-systems",
            "source": "exp_delay.py",
            "broken": (
                "def compute_delay(base: float, attempt: int, cap: float) -> float:\n"
                "    return base * attempt\n"
            ),
            "solution": (
                "def compute_delay(base: float, attempt: int, cap: float) -> float:\n"
                "    if attempt < 0 or base < 0 or cap < 0:\n        raise ValueError('arguments must be non-negative')\n"
                "    return min(cap, base * (2 ** attempt))\n"
            ),
            "test_name": "test_exp_delay.py",
            "test": (
                "import unittest\nfrom exp_delay import compute_delay\n"
                "class T(unittest.TestCase):\n"
                "    def test_exp(self):\n"
                "        self.assertEqual(compute_delay(1.0, 0, 10.0), 1.0)\n"
                "        self.assertEqual(compute_delay(1.0, 3, 10.0), 8.0)\n"
                "        self.assertEqual(compute_delay(1.0, 5, 10.0), 10.0)\n"
            ),
            "objective": "Fix compute_delay in exp_delay.py to use capped exponential growth min(cap, base * 2**attempt).",
        },
    ]


def _build_refactoring_parsing_tasks() -> list[dict[str, Any]]:
    """14 distinct refactoring & parsing tasks."""
    return [
        {
            "name": "train-parse-env-file",
            "category": "refactoring-parsing",
            "source": "dotenv_parse.py",
            "broken": (
                "def parse_dotenv(text: str) -> dict[str, str]:\n"
                "    out = {}\n"
                "    for line in text.splitlines():\n"
                "        k, v = line.split('=')\n        out[k] = v\n"
                "    return out\n"
            ),
            "solution": (
                "def parse_dotenv(text: str) -> dict[str, str]:\n"
                "    out: dict[str, str] = {}\n"
                "    for raw in text.splitlines():\n"
                "        line = raw.strip()\n"
                "        if not line or line.startswith('#') or '=' not in line:\n            continue\n"
                "        k, v = line.split('=', 1)\n"
                "        val = v.strip()\n"
                "        if len(val) >= 2 and val[0] == val[-1] and val[0] in {'\"', \"'\"}:\n            val = val[1:-1]\n"
                "        out[k.strip()] = val\n"
                "    return out\n"
            ),
            "test_name": "test_dotenv_parse.py",
            "test": (
                "import unittest\nfrom dotenv_parse import parse_dotenv\n"
                "class T(unittest.TestCase):\n"
                "    def test_env(self):\n"
                "        raw = '# comment\\n\\nAPI_URL = \"https://a.test/x=1\"\\nPORT=8080\\n'\n"
                "        self.assertEqual(parse_dotenv(raw), {'API_URL': 'https://a.test/x=1', 'PORT': '8080'})\n"
            ),
            "objective": "Fix parse_dotenv in dotenv_parse.py to skip comments/blanks, split on first '=', and strip matching quotes.",
        },
        {
            "name": "train-parse-query-string",
            "category": "refactoring-parsing",
            "source": "qs.py",
            "broken": (
                "def parse_query(qs: str) -> dict[str, list[str]]:\n"
                "    return {p.split('=')[0]: [p.split('=')[1]] for p in qs.split('&') if '=' in p}\n"
            ),
            "solution": (
                "def parse_query(qs: str) -> dict[str, list[str]]:\n"
                "    cleaned = qs.lstrip('?')\n    out: dict[str, list[str]] = {}\n"
                "    for part in cleaned.split('&'):\n"
                "        if not part:\n            continue\n"
                "        k, _, v = part.partition('=')\n"
                "        out.setdefault(k, []).append(v)\n"
                "    return out\n"
            ),
            "test_name": "test_qs.py",
            "test": (
                "import unittest\nfrom qs import parse_query\n"
                "class T(unittest.TestCase):\n"
                "    def test_multi_key(self):\n"
                "        self.assertEqual(parse_query('?tag=a&tag=b&empty='), {'tag': ['a', 'b'], 'empty': ['']})\n"
            ),
            "objective": "Fix parse_query in qs.py to strip leading '?', preserve repeated keys as lists, and handle empty values.",
        },
        {
            "name": "train-parse-dotted-dict",
            "category": "refactoring-parsing",
            "source": "dotted.py",
            "broken": (
                "from typing import Any\n\n"
                "def get_nested(data: dict[str, Any], path: str, default: Any = None) -> Any:\n"
                "    return data.get(path, default)\n"
            ),
            "solution": (
                "from typing import Any\n\n"
                "def get_nested(data: dict[str, Any], path: str, default: Any = None) -> Any:\n"
                "    cur: Any = data\n"
                "    for part in path.split('.'):\n"
                "        if isinstance(cur, dict) and part in cur:\n            cur = cur[part]\n"
                "        else:\n            return default\n"
                "    return cur\n"
            ),
            "test_name": "test_dotted.py",
            "test": (
                "import unittest\nfrom dotted import get_nested\n"
                "class T(unittest.TestCase):\n"
                "    def test_lookup(self):\n"
                "        d = {'a': {'b': {'c': 42}}}\n"
                "        self.assertEqual(get_nested(d, 'a.b.c'), 42)\n"
                "        self.assertEqual(get_nested(d, 'a.x.c', -1), -1)\n"
            ),
            "objective": "Fix get_nested in dotted.py to traverse dotted key paths safely and return default on missing keys.",
        },
        {
            "name": "train-parse-human-bytes",
            "category": "refactoring-parsing",
            "source": "human_size.py",
            "broken": "def format_bytes(n: int) -> str:\n    return f'{n} B'\n",
            "solution": (
                "def format_bytes(n: int) -> str:\n"
                "    if n < 0:\n        raise ValueError('size must be non-negative')\n"
                "    units = ('B', 'KiB', 'MiB', 'GiB')\n"
                "    val = float(n)\n"
                "    for unit in units:\n"
                "        if val < 1024.0 or unit == units[-1]:\n"
                "            return f'{int(val)} B' if unit == 'B' else f'{val:.1f} {unit}'\n"
                "        val /= 1024.0\n"
                "    return f'{val:.1f} GiB'\n"
            ),
            "test_name": "test_human_size.py",
            "test": (
                "import unittest\nfrom human_size import format_bytes\n"
                "class T(unittest.TestCase):\n"
                "    def test_units(self):\n"
                "        self.assertEqual(format_bytes(512), '512 B')\n"
                "        self.assertEqual(format_bytes(1536), '1.5 KiB')\n"
                "        self.assertEqual(format_bytes(1024 * 1024), '1.0 MiB')\n"
            ),
            "objective": "Fix format_bytes in human_size.py to format byte counts using binary units (B, KiB, MiB, GiB) with 1 decimal place.",
        },
        {
            "name": "train-parse-template-vars",
            "category": "refactoring-parsing",
            "source": "templater.py",
            "broken": (
                "def render_template(tpl: str, ctx: dict[str, str]) -> str:\n"
                "    for k, v in ctx.items():\n        tpl = tpl.replace('{' + k + '}', v)\n"
                "    return tpl\n"
            ),
            "solution": (
                "import re\n\n"
                "def render_template(tpl: str, ctx: dict[str, str]) -> str:\n"
                "    def repl(match: re.Match[str]) -> str:\n"
                "        key = match.group(1).strip()\n"
                "        if key not in ctx:\n            raise KeyError(key)\n"
                "        return str(ctx[key])\n"
                "    return re.sub(r'\\{\\{\\s*([a-zA-Z0-9_]+)\\s*\\}\\}', repl, tpl)\n"
            ),
            "test_name": "test_templater.py",
            "test": (
                "import unittest\nfrom templater import render_template\n"
                "class T(unittest.TestCase):\n"
                "    def test_mustache(self):\n"
                "        self.assertEqual(render_template('Hi {{ name }}!', {'name': 'Ada'}), 'Hi Ada!')\n"
                "        with self.assertRaises(KeyError):\n            render_template('Hi {{ missing }}', {})\n"
            ),
            "objective": "Fix render_template in templater.py to substitute {{ var }} placeholders in one pass and raise KeyError for missing keys.",
        },
        {
            "name": "train-parse-url-join",
            "category": "refactoring-parsing",
            "source": "url_joiner.py",
            "broken": "def join_url(base: str, *parts: str) -> str:\n    return '/'.join([base, *parts])\n",
            "solution": (
                "def join_url(base: str, *parts: str) -> str:\n"
                "    cleaned = [base.rstrip('/')]\n"
                "    for part in parts:\n"
                "        seg = part.strip('/')\n"
                "        if seg:\n            cleaned.append(seg)\n"
                "    return '/'.join(cleaned)\n"
            ),
            "test_name": "test_url_joiner.py",
            "test": (
                "import unittest\nfrom url_joiner import join_url\n"
                "class T(unittest.TestCase):\n"
                "    def test_slashes(self):\n"
                "        self.assertEqual(join_url('https://api.test/', '/v1/', 'users/'), 'https://api.test/v1/users')\n"
                "        self.assertEqual(join_url('https://api.test', '', '/health'), 'https://api.test/health')\n"
            ),
            "objective": "Fix join_url in url_joiner.py to avoid duplicate or empty slashes between URL segments.",
        },
        {
            "name": "train-parse-logfmt",
            "category": "refactoring-parsing",
            "source": "logfmt.py",
            "broken": (
                "def parse_logfmt(line: str) -> dict[str, str]:\n"
                "    return dict(part.split('=') for part in line.split())\n"
            ),
            "solution": (
                "import shlex\n\n"
                "def parse_logfmt(line: str) -> dict[str, str]:\n"
                "    out: dict[str, str] = {}\n"
                "    for token in shlex.split(line):\n"
                "        if '=' in token:\n            k, v = token.split('=', 1)\n            out[k] = v\n"
                "    return out\n"
            ),
            "test_name": "test_logfmt.py",
            "test": (
                "import unittest\nfrom logfmt import parse_logfmt\n"
                "class T(unittest.TestCase):\n"
                "    def test_quoted_values(self):\n"
                "        row = parse_logfmt('level=info msg=\"request complete\" code=200')\n"
                "        self.assertEqual(row, {'level': 'info', 'msg': 'request complete', 'code': '200'})\n"
            ),
            "objective": "Fix parse_logfmt in logfmt.py to support quoted values containing spaces.",
        },
        {
            "name": "train-parse-md-table",
            "category": "refactoring-parsing",
            "source": "md_table.py",
            "broken": (
                "def render_table(headers: list[str], rows: list[list[str]]) -> str:\n"
                "    return '\\n'.join('|'.join(r) for r in [headers, *rows])\n"
            ),
            "solution": (
                "def render_table(headers: list[str], rows: list[list[str]]) -> str:\n"
                "    head = '| ' + ' | '.join(headers) + ' |'\n"
                "    sep = '| ' + ' | '.join('---' for _ in headers) + ' |'\n"
                "    body = ['| ' + ' | '.join(r) + ' |' for r in rows]\n"
                "    return '\\n'.join([head, sep, *body])\n"
            ),
            "test_name": "test_md_table.py",
            "test": (
                "import unittest\nfrom md_table import render_table\n"
                "class T(unittest.TestCase):\n"
                "    def test_gfm(self):\n"
                "        out = render_table(['A', 'B'], [['1', '2']])\n"
                "        self.assertEqual(out, '| A | B |\\n| --- | --- |\\n| 1 | 2 |')\n"
            ),
            "objective": "Fix render_table in md_table.py to emit a valid GitHub-flavored Markdown table with separator row.",
        },
        {
            "name": "train-parse-cli-flags",
            "category": "refactoring-parsing",
            "source": "flags.py",
            "broken": (
                "def parse_flags(argv: list[str]) -> dict[str, str | bool]:\n"
                "    return {arg.lstrip('-'): True for arg in argv if arg.startswith('--')}\n"
            ),
            "solution": (
                "def parse_flags(argv: list[str]) -> dict[str, str | bool]:\n"
                "    out: dict[str, str | bool] = {}\n    idx = 0\n"
                "    while idx < len(argv):\n"
                "        tok = argv[idx]\n"
                "        if tok.startswith('--'):\n"
                "            body = tok[2:]\n"
                "            if '=' in body:\n"
                "                k, v = body.split('=', 1)\n                out[k] = v\n"
                "            elif idx + 1 < len(argv) and not argv[idx + 1].startswith('--'):\n"
                "                out[body] = argv[idx + 1]\n                idx += 1\n"
                "            else:\n                out[body] = True\n"
                "        idx += 1\n"
                "    return out\n"
            ),
            "test_name": "test_flags.py",
            "test": (
                "import unittest\nfrom flags import parse_flags\n"
                "class T(unittest.TestCase):\n"
                "    def test_mixed(self):\n"
                "        self.assertEqual(parse_flags(['--verbose', '--port=8080', '--host', 'localhost']), "
                "{'verbose': True, 'port': '8080', 'host': 'localhost'})\n"
            ),
            "objective": "Fix parse_flags in flags.py to parse boolean flags, --key=val pairs, and --key val pairs.",
        },
        {
            "name": "train-parse-cron-field",
            "category": "refactoring-parsing",
            "source": "cron_field.py",
            "broken": (
                "def expand_field(expr: str, lo: int, hi: int) -> list[int]:\n"
                "    return [int(expr)]\n"
            ),
            "solution": (
                "def expand_field(expr: str, lo: int, hi: int) -> list[int]:\n"
                "    values: set[int] = set()\n"
                "    for part in expr.split(','):\n"
                "        if part == '*':\n            values.update(range(lo, hi + 1))\n"
                "        elif part.startswith('*/'):\n            step = int(part[2:])\n            values.update(range(lo, hi + 1, step))\n"
                "        elif '-' in part:\n            a, b = part.split('-', 1)\n            values.update(range(int(a), int(b) + 1))\n"
                "        else:\n            values.add(int(part))\n"
                "    return sorted(v for v in values if lo <= v <= hi)\n"
            ),
            "test_name": "test_cron_field.py",
            "test": (
                "import unittest\nfrom cron_field import expand_field\n"
                "class T(unittest.TestCase):\n"
                "    def test_cron(self):\n"
                "        self.assertEqual(expand_field('*/15', 0, 59), [0, 15, 30, 45])\n"
                "        self.assertEqual(expand_field('1,3-5', 0, 10), [1, 3, 4, 5])\n"
            ),
            "objective": "Fix expand_field in cron_field.py to support *, */step, a-b ranges, and comma-separated lists.",
        },
        {
            "name": "train-parse-diff-stat",
            "category": "refactoring-parsing",
            "source": "diffstat.py",
            "broken": (
                "def count_changes(diff_text: str) -> tuple[int, int]:\n"
                "    adds = sum(1 for line in diff_text.splitlines() if line.startswith('+'))\n"
                "    dels = sum(1 for line in diff_text.splitlines() if line.startswith('-'))\n"
                "    return adds, dels\n"
            ),
            "solution": (
                "def count_changes(diff_text: str) -> tuple[int, int]:\n"
                "    adds = 0\n    dels = 0\n"
                "    for line in diff_text.splitlines():\n"
                "        if line.startswith('+++') or line.startswith('---'):\n            continue\n"
                "        if line.startswith('+'):\n            adds += 1\n"
                "        elif line.startswith('-'):\n            dels += 1\n"
                "    return adds, dels\n"
            ),
            "test_name": "test_diffstat.py",
            "test": (
                "import unittest\nfrom diffstat import count_changes\n"
                "class T(unittest.TestCase):\n"
                "    def test_ignores_headers(self):\n"
                "        d = '--- a/x.py\\n+++ b/x.py\\n@@ -1 +1 @@\\n-old\\n+new\\n+extra\\n'\n"
                "        self.assertEqual(count_changes(d), (2, 1))\n"
            ),
            "objective": "Fix count_changes in diffstat.py so --- and +++ diff file headers are not counted as line edits.",
        },
        {
            "name": "train-parse-glob-match",
            "category": "refactoring-parsing",
            "source": "glob_util.py",
            "broken": (
                "import re\n\n"
                "def glob_to_regex(pattern: str) -> str:\n"
                "    return '^' + pattern.replace('*', '.*') + '$'\n"
            ),
            "solution": (
                "import re\n\n"
                "def glob_to_regex(pattern: str) -> str:\n"
                "    parts = []\n"
                "    for ch in pattern:\n"
                "        if ch == '*':\n            parts.append('.*')\n"
                "        elif ch == '?':\n            parts.append('.')\n"
                "        else:\n            parts.append(re.escape(ch))\n"
                "    return '^' + ''.join(parts) + '$'\n"
            ),
            "test_name": "test_glob_util.py",
            "test": (
                "import re, unittest\nfrom glob_util import glob_to_regex\n"
                "class T(unittest.TestCase):\n"
                "    def test_escapes_dots(self):\n"
                "        rx = re.compile(glob_to_regex('file?.py'))\n"
                "        self.assertIsNotNone(rx.match('file1.py'))\n"
                "        self.assertIsNone(rx.match('file1Xpy'))\n"
            ),
            "objective": "Fix glob_to_regex in glob_util.py to escape regex metacharacters like '.' and convert '?' to '.'.",
        },
        {
            "name": "train-parse-host-extract",
            "category": "refactoring-parsing",
            "source": "host_util.py",
            "broken": (
                "def extract_host(url: str) -> str:\n"
                "    return url.split('/')[2]\n"
            ),
            "solution": (
                "from urllib.parse import urlparse\n\n"
                "def extract_host(url: str) -> str:\n"
                "    parsed = urlparse(url if '://' in url else 'http://' + url)\n"
                "    if not parsed.hostname:\n        raise ValueError(f'No host in URL: {url}')\n"
                "    return parsed.hostname.lower()\n"
            ),
            "test_name": "test_host_util.py",
            "test": (
                "import unittest\nfrom host_util import extract_host\n"
                "class T(unittest.TestCase):\n"
                "    def test_hosts(self):\n"
                "        self.assertEqual(extract_host('HTTPS://Example.COM:8443/path'), 'example.com')\n"
                "        self.assertEqual(extract_host('api.local/v1'), 'api.local')\n"
            ),
            "objective": "Fix extract_host in host_util.py to lowercase the hostname, strip ports, and handle scheme-less URLs.",
        },
        {
            "name": "train-parse-word-wrap",
            "category": "refactoring-parsing",
            "source": "wrapper.py",
            "broken": (
                "def wrap_words(text: str, width: int) -> list[str]:\n"
                "    return [text[i : i + width] for i in range(0, len(text), width)]\n"
            ),
            "solution": (
                "def wrap_words(text: str, width: int) -> list[str]:\n"
                "    if width <= 0:\n        raise ValueError('width must be positive')\n"
                "    lines: list[str] = []\n    current: list[str] = []\n    cur_len = 0\n"
                "    for word in text.split():\n"
                "        if current and cur_len + 1 + len(word) > width:\n"
                "            lines.append(' '.join(current))\n            current = [word]\n            cur_len = len(word)\n"
                "        else:\n"
                "            cur_len += len(word) + (1 if current else 0)\n            current.append(word)\n"
                "    if current:\n        lines.append(' '.join(current))\n"
                "    return lines\n"
            ),
            "test_name": "test_wrapper.py",
            "test": (
                "import unittest\nfrom wrapper import wrap_words\n"
                "class T(unittest.TestCase):\n"
                "    def test_wrap(self):\n"
                "        self.assertEqual(wrap_words('alpha beta gamma delta', 10), ['alpha beta', 'gamma', 'delta'])\n"
            ),
            "objective": "Fix wrap_words in wrapper.py to wrap on word boundaries without splitting words mid-character.",
        },
    ]


def generate_tasks() -> list[dict[str, Any]]:
    """Return all 56 deterministic Python training tasks across 4 categories."""
    return [
        *_build_bugfix_tasks(),
        *_build_data_structure_tasks(),
        *_build_concurrency_systems_tasks(),
        *_build_refactoring_parsing_tasks(),
    ]


def validate_no_leakage(
    tasks: Sequence[Mapping[str, Any]],
    *,
    heldout_fingerprints: Sequence[dataset.HeldoutFingerprint] | None = None,
) -> dict[str, Any]:
    """Validate every generated training task against the held-out evaluation leakage guard."""
    fps = list(heldout_fingerprints) if heldout_fingerprints is not None else evaluate.heldout_fingerprints()
    guard = dataset.LeakageGuard(fps)
    leaked: list[dict[str, str]] = []
    for task in tasks:
        src_name = str(task["source"])
        sources = {
            src_name: str(task["broken"]),
            f"solution/{src_name}": str(task["solution"]),
        }
        is_leaked, reason = guard.check(
            task_id=str(task["name"]),
            objective=str(task["objective"]),
            sources=sources,
        )
        if is_leaked:
            leaked.append({"name": str(task["name"]), "reason": str(reason)})
    return {
        "total_tasks": len(tasks),
        "heldout_registry_sha256": guard.registry_sha256,
        "heldout_tasks_guarded": len(fps),
        "leaked_count": len(leaked),
        "leaked": leaked,
        "clean": len(leaked) == 0,
    }


def self_verify_task(task: Mapping[str, Any]) -> dict[str, Any]:
    """Confirm broken code fails unit tests and reference solution passes in an isolated temp dir."""
    with TemporaryDirectory(prefix="engineer-train-verify-") as temp:
        root = Path(temp)
        (root / str(task["test_name"])).write_text(str(task["test"]), encoding="utf-8")
        src_path = root / str(task["source"])

        src_path.write_text(str(task["broken"]), encoding="utf-8")
        broken_res = checks.execute([sys.executable, "-B", "-m", "unittest", "-v"], 15.0, cwd=root)

        src_path.write_text(str(task["solution"]), encoding="utf-8")
        sol_res = checks.execute([sys.executable, "-B", "-m", "unittest", "-v"], 15.0, cwd=root)

        ok = broken_res["exit"] != 0 and sol_res["exit"] == 0
        return {
            "name": str(task["name"]),
            "ok": ok,
            "broken_exit": broken_res["exit"],
            "solution_exit": sol_res["exit"],
        }


def run_ollama_collection(
    tasks: Sequence[Mapping[str, Any]],
    *,
    model: str,
    state_dir: Path,
    max_repairs: int = 2,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute generated tasks through the real Local Engineer worker to collect v2 manifests."""
    store = Store(state_dir.resolve())
    verified = 0
    results: list[dict[str, Any]] = []
    for task in tasks:
        with TemporaryDirectory(prefix="engineer-train-job-") as temp:
            project = Path(temp) / "repo"
            subprocess.run(["git", "init", "-q", str(project)], check=True, timeout=30)
            repo.git(project, "config", "core.autocrlf", "false")
            (project / str(task["source"])).write_text(str(task["broken"]), encoding="utf-8")
            (project / str(task["test_name"])).write_text(str(task["test"]), encoding="utf-8")
            repo.git(project, "add", ".")
            repo.git(
                project,
                "-c",
                "user.name=TrainGen",
                "-c",
                "user.email=traingen@example.invalid",
                "-c",
                "commit.gpgsign=false",
                "commit",
                "-qm",
                f"Task {task['name']}",
            )
            proj_name = f"train-{task['name']}"
            store.register(proj_name, project, [[sys.executable, "-m", "unittest", "-v"]], checks.LOCAL_BACKEND)
            tid = store.enqueue(
                proj_name,
                repo.revision(project),
                str(task["objective"]),
                "edit",
                model,
                0,
                None,
                [str(task["source"]), str(task["test_name"])],
            )
            res = worker.run(store, tid, max_repairs=max_repairs, temperature=0.0, seed=seed) or {}
            if res.get("status") == "verified":
                verified += 1
            results.append({"name": task["name"], "task_id": tid, "status": res.get("status")})
    return {"model": model, "state_dir": str(state_dir), "total": len(tasks), "verified": verified, "results": results}


def main(argv: Sequence[str] | None = None) -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, help="Write generated tasks to a JSONL file")
    cli.add_argument("--verify", action="store_true", help="Verify broken fails and solution passes for every task")
    cli.add_argument("--limit", type=int, help="Optional cap on number of tasks")
    cli.add_argument("--run-ollama", action="store_true", help="Run tasks against a local Ollama model to collect manifests")
    cli.add_argument("--model", help="Ollama model tag for --run-ollama")
    cli.add_argument("--state", type=Path, help="ENGINEER_HOME directory for collected manifests")
    args = cli.parse_args(argv)

    tasks = generate_tasks()
    if args.limit is not None:
        tasks = tasks[: max(0, args.limit)]

    audit = validate_no_leakage(tasks)
    if not audit["clean"]:
        raise SystemExit(f"Leakage detected in generated training tasks: {audit['leaked']}")

    summary: dict[str, Any] = {"leakage_audit": audit}
    if args.verify:
        checks_out = [self_verify_task(t) for t in tasks]
        failed = [c for c in checks_out if not c["ok"]]
        summary["self_verify"] = {"total": len(checks_out), "passed": len(checks_out) - len(failed), "failed": failed}
        if failed:
            raise SystemExit(f"Task self-verification failed: {failed}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            "".join(json.dumps(t, sort_keys=True, ensure_ascii=True) + "\n" for t in tasks),
            encoding="utf-8",
        )
        summary["exported"] = str(args.out)

    if args.run_ollama:
        if not args.model or not args.state:
            raise SystemExit("--run-ollama requires --model TAG and --state DIR")
        summary["collection"] = run_ollama_collection(tasks, model=args.model, state_dir=args.state)

    print(json.dumps(summary, indent=2, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
