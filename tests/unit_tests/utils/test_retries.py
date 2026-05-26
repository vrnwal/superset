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

from unittest.mock import MagicMock

import backoff
import pytest

from superset.utils.retries import retry_call


def _make_mock(**kwargs: object) -> MagicMock:
    """Create a MagicMock with __name__ set so backoff logging works."""
    mock = MagicMock(**kwargs)
    mock.__name__ = "mock_func"
    return mock


def test_retry_call_succeeds_on_first_try() -> None:
    func = _make_mock(return_value="ok")
    result = retry_call(func, max_tries=3)
    assert result == "ok"
    func.assert_called_once()


def test_retry_call_succeeds_after_transient_failures() -> None:
    func = _make_mock(side_effect=[ValueError("fail"), ValueError("fail"), "ok"])
    result = retry_call(
        func, exception=ValueError, max_tries=5, interval=0, jitter=None
    )
    assert result == "ok"
    assert func.call_count == 3


def test_retry_call_exhaustion_raises() -> None:
    func = _make_mock(side_effect=ValueError("always fails"))
    with pytest.raises(ValueError, match="always fails"):
        retry_call(func, exception=ValueError, max_tries=3, interval=0, jitter=None)
    assert func.call_count == 3


def test_retry_call_does_not_retry_unmatched_exception() -> None:
    func = _make_mock(side_effect=TypeError("wrong type"))
    with pytest.raises(TypeError, match="wrong type"):
        retry_call(func, exception=ValueError, max_tries=5, interval=0, jitter=None)
    func.assert_called_once()


def test_retry_call_passes_fargs_and_fkwargs() -> None:
    func = _make_mock(return_value="result")
    result = retry_call(
        func,
        max_tries=1,
        fargs=[1, "two"],
        fkwargs={"key": "value"},
    )
    assert result == "result"
    func.assert_called_once_with(1, "two", key="value")


def test_retry_call_default_fargs_and_fkwargs() -> None:
    func = _make_mock(return_value="result")
    result = retry_call(func, max_tries=1)
    assert result == "result"
    func.assert_called_once_with()


def test_retry_call_with_custom_strategy() -> None:
    func = _make_mock(side_effect=[ValueError("fail"), "ok"])
    result = retry_call(
        func,
        strategy=backoff.expo,
        exception=ValueError,
        max_tries=3,
        factor=0,
        jitter=None,
    )
    assert result == "ok"
    assert func.call_count == 2


def test_retry_call_preserves_return_value_types() -> None:
    func = _make_mock(return_value={"key": [1, 2, 3]})
    result = retry_call(func, max_tries=1)
    assert result == {"key": [1, 2, 3]}


def test_retry_call_with_exception_subclass() -> None:
    """retry_call catches subclasses of the specified exception."""

    class CustomError(ValueError):
        pass

    func = _make_mock(side_effect=[CustomError("sub"), "ok"])
    result = retry_call(
        func, exception=ValueError, max_tries=3, interval=0, jitter=None
    )
    assert result == "ok"
    assert func.call_count == 2
