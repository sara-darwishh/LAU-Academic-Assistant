import pytest
from openai import APIConnectionError, APIStatusError

from conftest import REQUEST, api_error, fake_llm
from lau_assistant import llm as llm_module
from lau_assistant.llm import (LLM, ModelOutputError, RateLimiter, call_with_retry, is_retryable,
                               parse_json_object)


def failing(*errors):
    """A request that raises each error in turn, then returns 'ok'."""
    left, sent = list(errors), []

    def request():
        sent.append(1)
        if left:
            raise left.pop(0)
        return "ok"
    return request, sent


@pytest.mark.parametrize("first,shortest", [
    (api_error(503), 1), (api_error(500), 1), (APIConnectionError(request=REQUEST), 1), (api_error(429), 5)])
def test_only_a_busy_server_or_lost_connection_gets_a_quick_first_retry(first, shortest):
    waits = []
    assert call_with_retry(failing(first, api_error(503))[0], sleep=waits.append) == "ok"
    assert shortest <= waits[0] <= shortest + 1 and 10 <= waits[1] <= 11


@pytest.mark.parametrize("code", [400, 401, 403, 404])
def test_permanent_errors_are_not_retried(code):
    request, sent = failing(api_error(code))
    with pytest.raises(APIStatusError):
        call_with_retry(request, sleep=lambda s: None)
    assert len(sent) == 1


def test_used_up_daily_quota_is_not_retried():
    assert is_retryable(api_error(429, "limit: GenerateRequestsPerMinute"))
    assert not is_retryable(api_error(429, "quotaId: GenerateRequestsPerDayPerProject"))


def test_gives_up_after_the_last_attempt():
    request, sent = failing(*[APIConnectionError(request=REQUEST)] * 9)
    with pytest.raises(APIConnectionError):
        call_with_retry(request, max_attempts=3, sleep=lambda s: None)
    assert len(sent) == 3


@pytest.mark.parametrize("code", [429, 503])
def test_server_can_ask_for_a_longer_wait(code):
    waits = []
    call_with_retry(failing(api_error(code, headers={"retry-after": "30"}))[0], sleep=waits.append)
    assert waits == [30]


def test_a_very_long_wait_is_refused():
    request, sent = failing(api_error(429, headers={"retry-after": "3600"}))
    with pytest.raises(APIStatusError):
        call_with_retry(request, sleep=lambda s: None)
    assert len(sent) == 1


def test_sdk_retries_are_switched_off(monkeypatch):
    for name, value in (("LLM_API_KEY", "k"), ("LLM_BASE_URL", "http://x"), ("LLM_MODEL", "m")):
        monkeypatch.setattr(llm_module.config, name, value)
    assert LLM().client.max_retries == 0


def test_example_key_counts_as_missing(monkeypatch):
    for name, value in (("LLM_API_KEY", "paste-your-key-here"), ("LLM_BASE_URL", "http://x"),
                        ("LLM_MODEL", "m")):
        monkeypatch.setattr(llm_module.config, name, value)
    with pytest.raises(RuntimeError, match=".env"):
        LLM()


def test_rate_limiter_allows_a_burst_then_waits():
    now = [0.0]

    def sleep(seconds):
        now[0] += seconds
    limiter = RateLimiter(2, clock=lambda: now[0], sleep=sleep)
    assert [limiter.wait(), limiter.wait()] == [0, 0]
    assert limiter.wait() == pytest.approx(60, abs=0.1)


@pytest.mark.parametrize("text", ['{"a": 1}', '```json\n{"a": 1}\n```', 'Sure! {"a": 1} Done.'])
def test_json_is_found(text):
    assert parse_json_object(text) == {"a": 1}


@pytest.mark.parametrize("text", ["", "hello", '{"a": ', "} {", "[1, 2]"])
def test_bad_json_is_reported(text):
    with pytest.raises(ModelOutputError):
        parse_json_object(text)


def test_bad_output_costs_at_most_two_requests():
    llm = fake_llm("bad", "bad", {"a": 1})
    with pytest.raises(ModelOutputError):
        llm.ask_json("s", "u")
    assert llm.usage.calls == 2 and llm.usage.input_tokens == 200


def test_failed_requests_are_counted_too():
    llm = fake_llm(api_error(503), {"a": 1})
    llm.ask_json("s", "u")
    assert (llm.usage.calls, llm.usage.retries, llm.usage.input_tokens) == (2, 1, 100)
    assert 1 <= llm.usage.waited_s <= 2


def test_cached_reply_is_not_a_request(tmp_path):
    llm = fake_llm({"a": 1}, cache_dir=tmp_path)
    assert llm.ask_json("s", "u") == llm.ask_json("s", "u")
    assert (llm.usage.calls, llm.usage.cached_calls, llm.usage.input_tokens) == (1, 1, 100)


def test_bad_replies_are_never_cached(tmp_path):
    llm = fake_llm("bad", "bad", {"a": 1}, cache_dir=tmp_path)
    with pytest.raises(ModelOutputError):
        llm.ask_json("s", "u")
    assert list(tmp_path.iterdir()) == []
    assert llm.ask_json("s", "u") == {"a": 1}


def test_damaged_cache_file_is_ignored(tmp_path):
    llm = fake_llm({"a": 1}, {"a": 1}, cache_dir=tmp_path)
    llm.ask_json("s", "u")
    next(tmp_path.glob("*.json")).write_text('{"mod', encoding="utf-8")
    assert llm.ask_json("s", "u") == {"a": 1} and llm.usage.calls == 2


def test_another_model_does_not_reuse_the_cache(tmp_path):
    first, second = fake_llm({"a": 1}, cache_dir=tmp_path), fake_llm({"a": 2}, cache_dir=tmp_path)
    second.model = "other-model"
    assert first.ask_json("s", "u") != second.ask_json("s", "u")


def test_cost_is_unknown_until_prices_are_set(monkeypatch):
    llm = fake_llm({"a": 1})
    llm.ask_json("s", "u")
    monkeypatch.setattr(llm_module.config, "PRICE_INPUT_PER_M", None)
    assert llm.usage.cost() is None
    monkeypatch.setattr(llm_module.config, "PRICE_INPUT_PER_M", 1.0)
    monkeypatch.setattr(llm_module.config, "PRICE_OUTPUT_PER_M", 5.0)
    assert llm.usage.cost() == pytest.approx((100 * 1 + 20 * 5) / 1_000_000)
