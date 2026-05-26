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
from unittest.mock import MagicMock, Mock, patch

import pytest

from superset.utils.retries import retry_call


def _make_func(
    side_effects: list[object] | None = None, return_value: object = None
) -> Mock:
    """Create a Mock with __name__ set so backoff's logger can reference it."""
    mock = Mock(side_effect=side_effects, return_value=return_value)
    mock.__name__ = "mocked_func"
    return mock


def test_retry_call_succeeds_on_first_try() -> None:
    func = _make_func(return_value="ok")
    result = retry_call(func, max_tries=3, interval=0)
    assert result == "ok"
    func.assert_called_once()


def test_retry_call_succeeds_after_transient_failures() -> None:
    func = _make_func(side_effects=[ValueError("fail"), ValueError("fail"), "ok"])
    result = retry_call(func, exception=ValueError, max_tries=3, interval=0)
    assert result == "ok"
    assert func.call_count == 3


def test_retry_call_raises_after_max_tries_exhausted() -> None:
    func = _make_func(side_effects=[ValueError("always")] * 3)
    with pytest.raises(ValueError, match="always"):
        retry_call(func, exception=ValueError, max_tries=3, interval=0)
    assert func.call_count == 3


def test_retry_call_does_not_catch_unfiltered_exception() -> None:
    func = _make_func(side_effects=[TypeError("wrong type")])
    with pytest.raises(TypeError, match="wrong type"):
        retry_call(func, exception=ValueError, max_tries=3, interval=0)
    func.assert_called_once()


def test_retry_call_forwards_fargs_and_fkwargs() -> None:
    func = _make_func(return_value="result")
    result = retry_call(
        func, fargs=[1, 2], fkwargs={"key": "value"}, max_tries=1, interval=0
    )
    assert result == "result"
    func.assert_called_once_with(1, 2, key="value")


def test_retry_call_defaults_fargs_and_fkwargs_to_empty() -> None:
    func = _make_func(return_value="result")
    result = retry_call(func, max_tries=1, interval=0)
    assert result == "result"
    func.assert_called_once_with()


@patch("superset.utils.retries.backoff.on_exception")
def test_retry_call_passes_strategy(mock_on_exception: MagicMock) -> None:
    inner = Mock(return_value="ok")
    mock_on_exception.return_value = lambda f: inner

    custom_strategy = Mock()
    retry_call(_make_func(), strategy=custom_strategy, max_tries=1, interval=0)

    mock_on_exception.assert_called_once()
    assert mock_on_exception.call_args[0][0] is custom_strategy


@patch("superset.utils.retries.backoff.on_exception")
def test_retry_call_passes_giveup_log_level(mock_on_exception: MagicMock) -> None:
    inner = Mock(return_value="ok")
    mock_on_exception.return_value = lambda f: inner

    retry_call(_make_func(), giveup_log_level=logging.ERROR, max_tries=1, interval=0)

    call_kwargs = mock_on_exception.call_args[1]
    assert call_kwargs["giveup_log_level"] == logging.ERROR


@patch("superset.utils.retries.backoff.on_exception")
def test_retry_call_default_giveup_log_level_is_warning(
    mock_on_exception: MagicMock,
) -> None:
    inner = Mock(return_value="ok")
    mock_on_exception.return_value = lambda f: inner

    retry_call(_make_func(), max_tries=1, interval=0)

    call_kwargs = mock_on_exception.call_args[1]
    assert call_kwargs["giveup_log_level"] == logging.WARNING


@patch("superset.utils.retries.backoff.on_exception")
def test_retry_call_forwards_extra_kwargs_to_backoff(
    mock_on_exception: MagicMock,
) -> None:
    inner = Mock(return_value="ok")
    mock_on_exception.return_value = lambda f: inner

    retry_call(_make_func(), max_tries=5, max_time=60, interval=0)

    call_kwargs = mock_on_exception.call_args[1]
    assert call_kwargs["max_tries"] == 5
    assert call_kwargs["max_time"] == 60


def test_retry_call_returns_func_return_value() -> None:
    func = _make_func(return_value={"data": [1, 2, 3]})
    result = retry_call(func, max_tries=1, interval=0)
    assert result == {"data": [1, 2, 3]}
