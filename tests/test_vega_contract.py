"""Real pinned Laya/Vega prompt contracts, without weights or network access."""
from copy import deepcopy
import importlib.util
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from grader import vega_runtime as runtime


pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("laya") is None or importlib.util.find_spec("vegaml") is None,
    reason="optional Laya/Vega runtime is not installed",
)


class CharacterTokenizer:
    """Give every synthetic character a distinct ID so truncation is observable."""
    bos_token_id = 0

    def __call__(self, text, *, add_special_tokens=False):
        assert add_special_tokens is False
        return {"input_ids": [ord(character) + 1 for character in text]}


@pytest.fixture
def contract():
    # These imports deliberately use the installed packages. Do not replace
    # their conversion, templates, or prompt builder with test doubles.
    from laya.vega import _to_vega_questions
    from vegaml._api import Vega
    from vegaml._common import TEMPLATES, build_prompt, option_texts

    runtime.verify_runtime_versions()
    tokenizer = CharacterTokenizer()
    engine = SimpleNamespace(
        cfg={"max_len": 512, "opt_max_tokens": 32, "query_first_max_state": 64},
        perc=SimpleNamespace(tok=tokenizer), _internal=Vega._internal,
    )
    agent = SimpleNamespace(vega=SimpleNamespace(engine=engine), predict=Mock())
    return SimpleNamespace(agent=agent, engine=engine, tok=tokenizer,
                           convert=_to_vega_questions, build=build_prompt,
                           templates=TEMPLATES, options=option_texts)


QUESTIONS = {
    "choice": {"type": "choice", "instructions": "Choose clarity.",
               "criteria": {"yes": "Clear", "no": "Unclear"}},
    "score": {"type": "score", "instructions": "Rate evidence.",
              "criteria": ["Missing", "Partial", "Complete"]},
}


@pytest.mark.parametrize("prefix_limit", [0, 64])
def test_actual_packages_preserve_each_prompt_span_and_token_count(contract, prefix_limit):
    contract.engine.cfg["query_first_max_state"] = prefix_limit
    state = "Synthetic evidence: A → B."
    state_ids = contract.tok(state)["input_ids"]
    expected_count = 0
    converted = contract.convert(QUESTIONS)
    assert set(converted) == set(QUESTIONS)
    for definition in converted.values():
        question = contract.engine._internal(definition)
        ids, spans = contract.build(
            contract.tok, state, question, 512, template=0,
            opt_max_tokens=32, query_first_max_state=prefix_limit, state_ids=state_ids,
        )
        assert ids[slice(*spans["state"])] == state_ids
        expected_question = contract.templates[0]["q"].format(
            t=question["t"], ins=question["ins"])
        assert ids[slice(*spans["question"])] == contract.tok(expected_question)["input_ids"]
        expected_options = [contract.templates[0]["opt"].format(o=option)
                            for option in contract.options(question)]
        assert [ids[slice(*span)] for span in spans["options"]] == [
            contract.tok(option)["input_ids"] for option in expected_options]
        expected_count += len(ids)
    assert runtime.complete_input_tokens(contract.agent, state, QUESTIONS, 512) == expected_count
    contract.agent.predict.assert_not_called()


@pytest.mark.parametrize("field", ["state", "instructions", "option"])
def test_actual_package_truncation_is_rejected_before_inference(contract, field):
    contract.engine.cfg["max_len"] = 256
    questions = {"choice": deepcopy(QUESTIONS["choice"])}
    state = "Synthetic evidence."
    if field == "state":
        # Fits the context by itself, but not alongside the real prompt wrappers.
        state = "x" * 250
        error = runtime.ContextExceeded
    elif field == "instructions":
        questions["choice"]["instructions"] = "x" * 257
        error = runtime.QuestionTooLong
    else:
        questions["choice"]["criteria"]["yes"] = "x" * 33
        error = runtime.QuestionTooLong
    definition = contract.engine._internal(contract.convert(questions)["choice"])
    ids, spans = contract.build(contract.tok, state, definition, 256,
                               opt_max_tokens=32, query_first_max_state=64)
    if field == "state":
        assert ids[slice(*spans["state"])] != contract.tok(state)["input_ids"]
    with pytest.raises(error):
        runtime.infer_complete(contract.agent, state, questions, 256)
    contract.agent.predict.assert_not_called()
