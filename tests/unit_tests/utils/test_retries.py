# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

from collections.abc import Callable

import pytest

from superset.utils.retries import retry_call


def _make_flaky(
    results: list[object],
) -> tuple[Callable[..., object], list[object]]:
    """Return a function that yields *results* in order, raising exceptions."""
    calls: list[object] = []

    def func(*args: object, **kwargs: object) -> object:
        calls.append((args, kwargs))
        value = results[len(calls) - 1]
        if isinstance(value, Exception):
            raise value
        return value

    return func, calls


def test_retry_call_succeeds_on_first_try() -> None:
    func, calls = _make_flaky(["ok"])
    result = retry_call(func, max_tries=3, interval=0)
    assert result == "ok"
    assert len(calls) == 1


def test_retry_call_succeeds_after_transient_failures() -> None:
    func, calls = _make_flaky([ValueError("fail"), ValueError("fail"), "ok"])
    result = retry_call(
        func,
        exception=ValueError,
        max_tries=3,
        interval=0,
    )
    assert result == "ok"
    assert len(calls) == 3


def test_retry_call_exhaustion_raises() -> None:
    func, calls = _make_flaky([ValueError("boom"), ValueError("boom")])
    with pytest.raises(ValueError, match="boom"):
        retry_call(func, exception=ValueError, max_tries=2, interval=0)
    assert len(calls) == 2


def test_retry_call_forwards_fargs_and_fkwargs() -> None:
    func, calls = _make_flaky(["done"])
    result = retry_call(
        func,
        max_tries=1,
        interval=0,
        fargs=[1, 2],
        fkwargs={"key": "val"},
    )
    assert result == "done"
    assert calls == [((1, 2), {"key": "val"})]


def test_retry_call_defaults_fargs_and_fkwargs_to_empty() -> None:
    func, calls = _make_flaky(["ok"])
    result = retry_call(func, max_tries=1, interval=0)
    assert result == "ok"
    assert calls == [((), {})]


def test_retry_call_exception_filtering_does_not_retry_unmatched() -> None:
    func, calls = _make_flaky([TypeError("wrong type")])
    with pytest.raises(TypeError, match="wrong type"):
        retry_call(func, exception=ValueError, max_tries=3, interval=0)
    assert len(calls) == 1


def test_retry_call_with_max_tries_one_does_not_retry() -> None:
    func, calls = _make_flaky([ValueError("fail")])
    with pytest.raises(ValueError, match="fail"):
        retry_call(func, exception=ValueError, max_tries=1, interval=0)
    assert len(calls) == 1


def test_retry_call_returns_value_from_successful_attempt() -> None:
    func, calls = _make_flaky([RuntimeError("err"), 42])
    result = retry_call(
        func,
        exception=RuntimeError,
        max_tries=3,
        interval=0,
    )
    assert result == 42
    assert len(calls) == 2
