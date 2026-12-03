"""PIC hit progress shares the native PC/PIC access order, not a second clock."""
import ast
import re
from pathlib import Path


def _clock_source():
    import os
    root = Path(os.environ["SGLANG_SOURCE_ROOT"])
    path = root / "python/sglang/srt/mem_cache/unified_cache/components/base.py"
    # This CPU-only contract also runs without importing SGLang/CUDA.
    text = path.read_text().split("def get_and_increase_time_counter()", 1)[1]
    text = re.split(r"\n(?:def |class )", text, maxsplit=1)[0]
    node = ast.parse("def get_and_increase_time_counter()" + text).body[0]
    ns = {"float64": float, "_LAST_ACCESS_TIME_COUNTER_FLOAT": 1.0,
          "_ACCESS_CLOCK": None}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), ns)
    return ns


def test_native_clock_orders_all_existing_pc_and_pic_callers():
    ns = _clock_source()
    it = iter([41, 43])  # independent native hit consumed sequence 42.
    ns["_ACCESS_CLOCK"] = lambda: next(it)
    clock = ns["get_and_increase_time_counter"]
    assert [clock(), clock()] == [41.0, 43.0]


def test_without_progress_clock_is_unchanged():
    ns = _clock_source()
    clock = ns["get_and_increase_time_counter"]
    assert [clock(), clock()] == [1.0, 2.0]
