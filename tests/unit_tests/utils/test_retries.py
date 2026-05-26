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

import logging
from unittest.mock import MagicMock, patch

import backoff
import pytest

from superset.utils.retries import retry_call


def _make_failing_func(
    exception: type[Exception],
    failures: int,
    return_value: object = "ok",
) -> MagicMock:
    """Return a MagicMock that raises *exception* for the first *failures*
    calls, then returns *return_value*.  The mock is given a ``__name__``
    attribute so that ``backoff``'s internal logging does not break.
    """
    side_effects: list[object] = [exception("boom")] * failures + [return_value]
    mock = MagicMock(side_effect=side_effects)
    mock.__name__ = "mocked_func"
    return mock


def test_retry_call_succeeds_on_first_try() -> None:
    func = MagicMock(return_value="ok")
    func.__name__ = "mocked_func"
    result = retry_call(func, fargs=[1, 2], fkwargs={"key": "val"}, max_tries=3)
    assert result == "ok"
    func.assert_called_once_with(1, 2, key="val")


def test_retry_call_succeeds_after_transient_failures() -> None:
    func = _make_failing_func(ValueError, failures=2)
    result = retry_call(
        func,
        exception=ValueError,
        max_tries=3,
        interval=0,
    )
    assert result == "ok"
    assert func.call_count == 3


def test_retry_call_exhaustion_raises() -> None:
    func = _make_failing_func(ValueError, failures=5)
    with pytest.raises(ValueError, match="boom"):
        retry_call(
            func,
            exception=ValueError,
            max_tries=2,
            interval=0,
        )
    assert func.call_count == 2


def test_retry_call_does_not_catch_unfiltered_exception() -> None:
    func = _make_failing_func(TypeError, failures=1)
    with pytest.raises(TypeError, match="boom"):
        retry_call(
            func,
            exception=ValueError,
            max_tries=3,
            interval=0,
        )
    assert func.call_count == 1


def test_retry_call_default_exception_catches_all() -> None:
    func = _make_failing_func(RuntimeError, failures=1)
    result = retry_call(func, max_tries=3, interval=0)
    assert result == "ok"
    assert func.call_count == 2


def test_retry_call_forwards_fargs_and_fkwargs() -> None:
    func = MagicMock(return_value="done")
    func.__name__ = "mocked_func"
    retry_call(
        func,
        fargs=["a", "b"],
        fkwargs={"x": 1},
        max_tries=1,
    )
    func.assert_called_once_with("a", "b", x=1)


def test_retry_call_defaults_fargs_and_fkwargs_to_empty() -> None:
    func = MagicMock(return_value="done")
    func.__name__ = "mocked_func"
    retry_call(func, max_tries=1)
    func.assert_called_once_with()


def test_retry_call_custom_strategy() -> None:
    func = _make_failing_func(ValueError, failures=1)
    result = retry_call(
        func,
        strategy=backoff.expo,
        exception=ValueError,
        max_tries=3,
        max_time=10,
        factor=0,
    )
    assert result == "ok"
    assert func.call_count == 2


def test_retry_call_giveup_log_level_default() -> None:
    func = MagicMock(return_value="ok")
    func.__name__ = "mocked_func"
    with patch("backoff.on_exception") as mock_on_exception:
        mock_on_exception.return_value = lambda f: f
        retry_call(func, max_tries=1)
        call_kwargs = mock_on_exception.call_args
        assert call_kwargs[1]["giveup_log_level"] == logging.WARNING


def test_retry_call_custom_giveup_log_level() -> None:
    func = MagicMock(return_value="ok")
    func.__name__ = "mocked_func"
    with patch("backoff.on_exception") as mock_on_exception:
        mock_on_exception.return_value = lambda f: f
        retry_call(func, giveup_log_level=logging.ERROR, max_tries=1)
        call_kwargs = mock_on_exception.call_args
        assert call_kwargs[1]["giveup_log_level"] == logging.ERROR
