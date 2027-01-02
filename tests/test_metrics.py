"""Parsing, and the interval that goes with every number.

The sample-size tests carry the measured numbers from the README on purpose: a
refactor that drops the interval, or swaps the paired difference for the
unpaired one, changes what those tests conclude about a real comparison.
"""

import math
from dataclasses import replace

import pytest

from litetune.metrics import (
    TERMINATORS,
    Z95,
    Proportion,
    QualityMetrics,
    ToolCall,
    Unavailable,
    agreement,
    carries_reasoning,
    difference,
    exact_mcnemar_p,
    paired_difference,
    parse_call,
    readable_name,
    reasoning_unclosed,
    reproduces_target,
    runtime_calls,
    same_answer,
    score,
    strip_reasoning,
    text_after_the_calls,
)

# -- the wire format --------------------------------------------------------


def test_parses_a_single_call():
    call = parse_call("call:change_background_color{color:<escape>red<escape>}")
    assert call == ToolCall("change_background_color", {"color": "red"})


def test_a_targets_types_survive_beside_the_flattened_arguments():
    """The comparison is untyped and stays untyped; rendering is not.

    `args` is what scoring reads and it is still strings. `raw` is what the
    renderer reads, because the runtime's parser distinguishes a bare `3` from
    an escaped one and a target flattened to `"3"` cannot say which it was.
    """
    call = ToolCall.from_target(
        {"name": "set", "args": {"n": 3, "ratio": 0.5, "on": True, "who": "ann", "gone": None}}
    )

    assert call is not None
    assert call.args == {"n": "3", "ratio": "0.5", "on": "true", "who": "ann", "gone": "null"}
    assert call.raw == {"n": 3, "ratio": 0.5, "on": True, "who": "ann", "gone": None}


def test_scoring_compares_answers_and_equality_what_an_application_is_handed():
    """Every number this project has published scored `3` and `"3"` as one
    answer, and scoring still does. Equality does not: an application handed
    the string is handed something else, and a relation where `"3"` and
    `"3.0"` both equal `3` and not each other cannot be equality -- a set of
    the three kept one or two of them depending on the order they went in.
    """
    typed = ToolCall("set", {"n": 3})
    from_wire = ToolCall("set", {"n": "3"})

    assert same_answer(typed, from_wire)
    assert typed != from_wire
    assert repr(typed) == "ToolCall('set', {'n': 3})"
    for values in ((3, "3", "3.0"), ("3.0", "3", 3), ("3", 3, "3.0")):
        assert len({ToolCall("set", {"n": v}) for v in values}) == 3
    # A split records the types, so a target read back renders as it did.
    assert typed.as_dict() == {"name": "set", "args": {"n": 3}}
    assert ToolCall.from_target(typed.as_dict()) == typed
    assert ToolCall.from_target(typed.as_dict()).raw == {"n": 3}


def test_parses_multiple_arguments():
    call = parse_call("call:set{a:<escape>1<escape>,b:<escape>two<escape>}")
    assert call is not None
    assert call.args == {"a": "1", "b": "two"}


def test_parses_a_bare_scalar_the_way_the_runtime_writes_it():
    call = parse_call("call:set{n:3,ratio:0.5,on:true,off:false,gone:null}")

    assert call is not None
    # Scoring stays untyped: the flattened view is what it compares.
    assert call.args == {"n": "3", "ratio": "0.5", "on": "true", "off": "false", "gone": "null"}
    assert call.raw == {"n": 3, "ratio": 0.5, "on": True, "off": False, "gone": None}


def test_parses_a_generation_mixing_both_forms():
    """The untuned base writes bare and every checkpoint trained before the
    format was measured writes escaped, so a comparison spans both -- sometimes
    inside one call."""
    call = parse_call("call:set{who:<escape>ann<escape>,n:3,label:<escape>7<escape>}")

    assert call is not None
    assert call.args == {"who": "ann", "n": "3", "label": "7"}
    assert call.raw == {"who": "ann", "n": 3, "label": "7"}


def test_an_escaped_number_still_parses_and_still_compares_equal():
    """What an old checkpoint emits has to keep scoring against a typed target.

    The comparison was untyped before this change and stays untyped, so a run
    measured last month and one measured today are the same measurement.
    """
    old = parse_call("call:set{n:<escape>3<escape>}")
    new = parse_call("call:set{n:3}")

    assert old is not None and new is not None
    assert same_answer(old, new)
    assert same_answer(old, ToolCall("set", {"n": 3}))
    assert old.raw == {"n": "3"}
    assert new.raw == {"n": 3}


def test_a_value_that_is_neither_escaped_nor_a_scalar_is_not_a_call():
    """A bare word is not a shape either renderer produces, and reading it as
    one would turn a malformed generation into a confident wrong answer."""
    assert parse_call("call:set{colour:red}") is None


def test_a_number_the_runtime_hands_back_as_a_double_is_the_integer_it_equals():
    """LiteRT-LM up to v0.16.1 read every `NUMBER` as an f64, so a call the model
    wrote as `hour:7` reached the caller as `7.0`; v0.17.1 and v0.18.0 still do
    past an i64. Compared as `"7.0"` against a
    target of `7`, every correct integer on the tool path scored wrong, and the
    difference landed in the conversion cost."""
    assert ToolCall("set_alarm", {"hour": 7.0}) == ToolCall("set_alarm", {"hour": 7})
    assert ToolCall("set_alarm", {"hour": 7.0}) == parse_call("call:set_alarm{hour:7}")
    assert ToolCall("set", {"n": 1e20}) == ToolCall("set", {"n": 10**20})
    # A number that is not an integer keeps its value, and stays unequal to
    # the integer beside it.
    assert ToolCall("set", {"ratio": 0.5}).args == {"ratio": "0.5"}
    assert ToolCall("set", {"n": 7.5}) != ToolCall("set", {"n": 7})


@pytest.mark.parametrize(
    "text",
    [
        "call:set{n:007}",  # INT is '0' | [1-9][0-9]*: no leading zero
        "call:set{n:\u0663}",  # an Arabic-Indic three: `\d` matched it, the lexer does not
        "call:set{n:1.5e-07}",  # FRAC and EXP never together
        "call:set{n:e5}",  # lexes, but fc_parser.rs fails to read it as a number
        "call:set{n:-}",
    ],
)
def test_a_number_the_runtimes_lexer_refuses_is_not_a_call(text):
    """Held to the grammar the runtime reads (`AntlrFcLexer.g4`, v0.17.1 and v0.18.0), and
    never raised: `007` used to reach `json.loads` and crash `verify` from the
    divergence check, which runs outside every guard."""
    assert parse_call(text) is None


def test_a_number_the_runtimes_lexer_reads_is_a_call():
    call = parse_call("call:set{a:0,b:-3,c:0.25,d:1e+16,e:-2E-3,f:.5}")

    assert call is not None
    assert call.raw == {"a": 0, "b": -3, "c": 0.25, "d": 1e16, "e": -0.002, "f": 0.5}
    # `0 == 0.0` in Python, so the type is asserted apart: rendered back, an
    # integer read as a float would be written `0.0`.
    assert [type(v) for v in call.raw.values()] == [int, int, float, float, float, float]


@pytest.mark.parametrize(
    "escape, value",
    # `fc_parser.rs` strips `<escape>` and `<|"|>` from a string's ends and
    # leaves `<ctrl46>` in it, so a value delimited by it comes back delimited.
    [("<escape>", "a,b"), ('<|"|>', "a,b"), ("<ctrl46>", "<ctrl46>a,b<ctrl46>")],
)
def test_every_escape_the_runtime_reads_delimits_a_string(escape, value):
    """The lexer's `ESCAPE` is three spellings, and `ESCAPED_STRING` ends at the
    first of any of them. Reading only one would score as correct a string the
    runtime cuts short; stripping all three would score as correct a string the
    runtime returns with its delimiters on."""
    assert parse_call(f"call:set{{s:{escape}a,b{escape}}}").raw == {"s": value}
    assert parse_call("call:set{s:<escape>a<ctrl46>b<escape>}") is None


@pytest.mark.parametrize("word", ["call", "true", "false", "null", "e5", "E10", "e-3", "E+5"])
def test_a_name_the_lexer_reads_as_another_token_is_not_a_call(word):
    """Found in review: these match the identifier pattern, but the lexer's
    `CALL`, `BOOLEAN`, `NULL_LITERAL` and `NUMBER` rules come first and win the
    tie, so the runtime's parser never sees an identifier there."""
    assert not readable_name(word)
    assert parse_call(f"call:{word}{{a:1}}") is None
    assert parse_call(f"call:f{{{word}:1}}") is None
    # Longer than the token it starts with, so `ID` wins.
    assert parse_call("call:f{called:1,nullable:2,e5x:3,e-3x:4}") is not None


@pytest.mark.parametrize(
    "text",
    ["call:set{a:1,}", "call:set{a:1 b:2}", "call:set{,a:1}", "call:set{a:1,,b:2}"],
)
def test_pairs_are_separated_the_way_the_parser_requires(text):
    """`object : '{' (pair (',' pair)*)? '}'`: a trailing comma, a missing one or
    a doubled one is a call the runtime refuses."""
    assert parse_call(text) is None


def test_a_key_given_twice_keeps_its_first_value():
    """`fc_parser.rs` ignores a repeated key; a parser that kept the last value
    would score as right a call the runtime reads as wrong."""
    assert parse_call("call:set{a:1,a:2}").raw == {"a": 1}


@pytest.mark.parametrize(
    "one, other, same",
    [
        (3.0, "3.0", True),  # an escaped number from a checkpoint trained before
        (7, 7.0, True),  # the runtime hands every number back as a double
        ("7", 7.0, True),
        # `_stringify` made these one answer before the format was read, and a
        # re-scored checkpoint keeps them.
        (True, "true", True),
        (None, "null", True),
        ([1, 2], [1.0, 2.0], True),  # every number in a list comes back a double too
        (["3", 2], [3.0, 2], True),  # and item by item, as a value on its own
        ({"a": "3"}, {"a": 3}, True),  # an object too, key by key
        ("1.0", "1", False),  # two strings stay two strings
        (7.5, 7, False),
        ("007", 7, False),  # not a number the lexer reads
        (True, 1, False),
        (False, None, False),
        # A list or an object is not the string json.dumps or str() writes for it.
        ([1, 2], "[1, 2]", False),
        ([], "[]", False),
        ({}, "{}", False),
        ({"a": 1}, "{'a': 1}", False),
    ],
)
def test_the_same_answer_whatever_its_spelling(one, other, same):
    """Found in review: comparing numbers by their string made an escaped `3.0`
    from an older checkpoint wrong against a target of `3.0`."""
    assert same_answer(ToolCall("f", {"x": one}), ToolCall("f", {"x": other})) is same
    assert same_answer(ToolCall("f", {"x": other}), ToolCall("f", {"x": one})) is same


@pytest.mark.parametrize(
    "one, other, equal",
    [
        (7, 7.0, True),  # the runtime hands every number back as a double
        (10**20, 1e20, True),
        ([1, 2], [1.0, 2.0], True),
        ({"a": 1}, {"a": 1.0}, True),
        ("7", 7, False),  # a string is never a number
        ("7", 7.0, False),
        (True, 1, False),  # nor a boolean
        (True, "true", False),
        (None, "null", False),
        ("a", "a ", False),  # whitespace is part of a string
        ([1], [1, 2], False),
    ],
)
def test_equal_calls_hand_an_application_the_same_json(one, other, equal):
    assert (ToolCall("f", {"x": one}) == ToolCall("f", {"x": other})) is equal
    assert (ToolCall("f", {"x": other}) == ToolCall("f", {"x": one})) is equal


def test_a_call_is_its_name_and_every_argument_in_any_order():
    call = ToolCall("f", {"a": 1, "b": "x"})

    for relation in (same_answer, lambda p, q: p == q):
        assert relation(call, ToolCall("f", {"b": "x", "a": 1}))
        assert not relation(call, ToolCall("g", {"a": 1, "b": "x"}))
        assert not relation(call, ToolCall("f", {"a": 1}))
        assert not relation(call, ToolCall("f", {"a": 1, "b": "x", "c": 2}))


START, END = "<start_function_call>", "<end_function_call>"


@pytest.mark.parametrize(
    "text, calls",
    [
        (f"{START}call:f{{a:1}}{END}", [ToolCall("f", {"a": 1})]),
        (f"Sure. {START}call:f{{}}{END}<end_of_turn>", [ToolCall("f", {})]),
        # `object?`, and whitespace between any two tokens
        (f"{START} call : f \n{END}", [ToolCall("f", {})]),
        (f"{START}call:f{{}}{END}{START}call:g{{}}{END}", [ToolCall("f", {}), ToolCall("g", {})]),
        (f"{START}call:f{{a:1}}{END}{START}call:g{{", [ToolCall("f", {"a": 1})]),
        (f"{START}{END}", []),
        ("call:f{a:1}", []),  # no markers: text
        (f"{START}call:f{{a:1}}", []),  # no end marker: text
        (f"call:f{{}}{END}{START}", []),  # reversed
        (f"call:f{{a:1}} {START}{END}", []),  # the call outside the markers is text
        (f"{START}call:f{{}}call:g{{}}{END}", None),  # two calls in one block
        (f"{START}call:f{{a:1}} and more{END}", None),
        (f"{START}not a call{END}call:f{{a:1}}", None),
        (f"{START}call:f{{a:1}}{END}{START}call:g{{a:}}{END}", None),  # one block fails all
        (f"{START}call:true{{}}{END}", None),  # `true` is not a name
        # A key the object already has: the runtime logs it and skips reading
        # its value, so a value it could not read there does not fail the reply.
        (f"{START}call:f{{a:1,a:e5}}{END}", [ToolCall("f", {"a": 1})]),
        (f"{START}call:f{{a:1,b:{{c:1,c:e5}}}}{END}", [ToolCall("f", {"a": 1, "b": {"c": 1}})]),
        # Its syntax still has to hold: the parse tree is built for it.
        (f"{START}call:f{{a:1,a:}}{END}", None),
        # Found in review: the grammar takes an array and an object as a value.
        (f"{START}call:f{{a:[1,<escape>x<escape>]}}{END}", [ToolCall("f", {"a": [1, "x"]})]),
        (
            f"{START}call:f{{a:{{b:true,c:null}}}}{END}",
            [ToolCall("f", {"a": {"b": True, "c": None}})],
        ),
        # And a character no lexer rule matches is skipped, not refused.
        (f"{START}call:f{{a:1}};{END}", [ToolCall("f", {"a": 1})]),
        (f"{START}call:f{{a:5.}}{END}", [ToolCall("f", {"a": 5})]),
        (f"{START}call:(f){{}}{END}", [ToolCall("f", {})]),
        (f"{START}call:f{{a:\x0b1}}{END}", [ToolCall("f", {"a": 1})]),
        (f"{START}call:f{{a:1e400}}{END}", [ToolCall("f", {"a": None})]),  # json! of inf
        (f"{START}call:f{{a:e5}}{END}", None),  # lexes, and Rust cannot parse it
        (f"{START}call:f{{a:1.5e3}}{END}", None),  # fraction and exponent never together
        (f"{START}call:f{{call:1}}{END}", None),  # `call` is not a key
        (f"{START} {END}", None),  # a block that is not empty is a call or nothing
        (f"{START}call:f{{}}\r{END}", [ToolCall("f", {})]),  # `\r` is the lexer's whitespace
        # The first end marker closes the block the first start marker opened,
        # and a second start marker inside it is not a call's start.
        (f"{START}call:f{{}} {START}call:g{{}}{END}", None),
    ],
)
def test_a_reply_is_read_as_the_runtime_reads_it(text, calls):
    """`parser_utils.cc`: text and marked blocks, each block one whole call,
    and one that is not fails the reply. Found in review: the reference and
    tune's check read the first call anywhere, and five shapes that the
    runtime reads differently were scored or trained as the call."""
    assert runtime_calls(text) == calls


def test_the_runtime_reads_an_integer_as_an_integer_and_the_rest_as_a_double():
    """`fc_parser.rs` at v0.17.1 and v0.18.0 tries `text.parse::<i64>()` before `f64`, so an
    integer reaches an application exact, 2**53 + 1 included; one past an i64,
    and anything with a fraction or an exponent, is the nearest double."""
    (call,) = runtime_calls(
        f"{START}call:f{{n:9007199254740993,m:7,k:-3,big:9223372036854775808,r:2.5,e:1e3}}{END}"
    )

    assert call.raw == {
        "n": 9007199254740993,
        "m": 7,
        "k": -3,
        "big": 9223372036854775808.0,
        "r": 2.5,
        "e": 1000.0,
    }
    assert [type(v) for v in call.raw.values()] == [int, int, int, float, float, float]
    assert call == ToolCall(
        "f", {"n": 9007199254740993, "m": 7, "k": -3, "big": 2**63, "r": 2.5, "e": 1000}
    )
    # `-0` parses as the i64 0, as Rust's `parse::<i64>` reads it.
    (zero,) = runtime_calls(f"{START}call:f{{z:-0}}{END}")
    assert zero.raw == {"z": 0} and type(zero.raw["z"]) is int
    # The last i64 stays exact; one past it does not.
    (edge,) = runtime_calls(f"{START}call:f{{a:9223372036854775807,b:-9223372036854775808}}{END}")
    assert edge.raw == {"a": 2**63 - 1, "b": -(2**63)}
    assert [type(v) for v in edge.raw.values()] == [int, int]


def test_a_number_past_pythons_digit_limit_is_read_as_the_runtime_reads_it():
    """`int` refuses text longer than 4300 digits; a double reads it."""
    call = parse_call("call:f{n:" + "1" * 5000 + "}")

    assert call is not None and call.raw == {"n": math.inf}
    assert not same_answer(ToolCall("f", {"n": "1" * 5000}), ToolCall("f", {"n": 1}))


def test_raw_is_derived_and_cannot_disagree_with_args():
    """A `raw` passed beside `args` compared as one answer and rendered as
    another. Derived, it follows `replace` too."""
    with pytest.raises(TypeError):
        ToolCall("set", {"n": 3}, raw={"n": "3"})

    moved = replace(ToolCall("set", {"n": 3}), args={"n": 5})
    assert moved.raw == {"n": 5}


def test_parses_a_call_in_its_markers_up_to_the_stop_token():
    """What a correctly trained model emits on the tool path's text side, and
    what the transformers reference now generates: the call in its markers,
    followed by the token the model stops on."""
    text = (
        "<start_function_call>call:set_alarm{hour:<escape>7<escape>}"
        "<end_function_call><start_function_response>"
    )

    assert parse_call(text) == ToolCall("set_alarm", {"hour": "7"})


def test_parses_a_call_with_no_arguments():
    assert parse_call("call:refresh{}") == ToolCall("refresh", {})


def test_value_may_contain_commas_and_braces():
    # Values are delimited by <escape>, not quoted, so splitting the body on
    # punctuation would truncate this one.
    call = parse_call("call:say{text:<escape>hello, {world}<escape>}")
    assert call is not None
    assert call.args["text"] == "hello, {world}"


def test_call_surrounded_by_other_text_still_parses():
    call = parse_call("sure!\ncall:open{app:<escape>maps<escape>}\n<end_of_turn>")
    assert call is not None
    assert call.name == "open"


def test_a_second_call_does_not_leak_into_the_first():
    """A model that emits two calls must score as its first one, not a merge.

    An earlier parser used a greedy `call:(\\w+)\\{(.*)\\}` over the whole
    text, which returned the first call's NAME with BOTH calls' arguments. On a
    dataset where 33% of training rows carry two calls and every scored row
    carries one, a model that learned to append a second call scored zero on an
    otherwise perfect answer -- 640 of 640 such cases -- and that read as a
    17-point fine-tuning regression for most of a day.

    This parser walks arguments from the head and stops at the first close, so
    it is correct by construction. The test exists so it stays that way: the
    invariant is invisible on single-call data, which is all the reference
    fixtures contain.
    """
    one = "call:set_alarm{hour:<escape>7<escape>}"
    two = one + "call:send_message{to:<escape>Ann<escape>,text:<escape>hi<escape>}"
    assert parse_call(two) == ToolCall(name="set_alarm", args={"hour": "7"})


def test_trailing_prose_after_a_call_is_ignored():
    """Chat-tuned models like to explain themselves after the call."""
    assert parse_call("call:mute{}\n\nI've muted the device for you.") == ToolCall(
        name="mute", args={}
    )


def test_text_without_a_call_is_not_a_call():
    assert parse_call("I would open the maps app.") is None


def test_unterminated_body_is_not_half_a_call():
    assert parse_call("call:open{app:<escape>maps<escape>") is None


def test_targets_are_stringified_because_the_format_is_untyped():
    target = ToolCall.from_target({"name": "wait", "args": {"seconds": 3, "loud": True, "x": None}})
    assert target is not None
    assert target.args == {"seconds": "3", "loud": "true", "x": "null"}


def test_an_integer_target_is_the_answer_the_model_emits_as_a_string():
    target = ToolCall.from_target({"name": "wait", "args": {"seconds": 3}})
    emitted = parse_call("call:wait{seconds:<escape>3<escape>}")
    assert target is not None and emitted is not None
    assert same_answer(emitted, target)
    assert score([target], ["call:wait{seconds:<escape>3<escape>}"]).exact_match.value == 1.0


def test_unlabelled_target_is_none_not_an_error():
    assert ToolCall.from_target(None) is None


def test_malformed_target_is_rejected_loudly():
    with pytest.raises(ValueError):
        ToolCall.from_target({"args": {"a": 1}})


# -- estimates --------------------------------------------------------------


def test_proportion_carries_n_and_an_interval():
    p = Proportion.of(87, 100)
    assert p.value == pytest.approx(0.87)
    assert p.n == 100
    assert p.ci95 == pytest.approx(1.959963985 * math.sqrt(0.87 * 0.13 / 100))


def test_an_empty_sample_has_no_estimate():
    # Returning 0.0 here would print as a score for a measurement never made.
    with pytest.raises(ValueError):
        Proportion.of(0, 0)


def test_the_interval_shrinks_with_the_sample():
    assert Proportion.of(64, 100).ci95 > Proportion.of(640, 1000).ci95


def test_a_difference_inside_the_interval_is_not_resolved():
    # n=64 is where three conclusions were drawn and later overturned.
    small_a = Proportion.of(56, 64)  # 0.875
    small_b = Proportion.of(54, 64)  # 0.844
    d = difference(small_a, small_b)
    assert not d.resolved
    assert "does not resolve" in d.detail


def test_paired_difference_resolves_what_the_unpaired_one_cannot():
    # The README's measured pair: 0.9094 float against 0.8906 converted, n=640.
    # The two models agree on most examples, so the unpaired interval is far too
    # blunt for the effect and the paired one is not.
    n = 640
    reference = [i < 557 for i in range(n)]
    candidate = [i < 538 for i in range(n)]  # every candidate error is a subset

    unpaired = difference(Proportion.of(557, n), Proportion.of(538, n))
    paired = paired_difference(reference, candidate)

    assert unpaired.value == pytest.approx(paired.value, abs=1e-9)
    assert not unpaired.resolved
    assert paired.resolved
    assert paired.discordant == 19
    assert paired.ci95 < unpaired.ci95


def test_the_exact_mcnemar_p_value():
    assert exact_mcnemar_p(0, 0) == 1.0
    assert exact_mcnemar_p(3, 3) == 1.0
    assert exact_mcnemar_p(4, 0) == exact_mcnemar_p(0, 4) == 0.125
    assert exact_mcnemar_p(5, 0) == 0.0625
    assert exact_mcnemar_p(6, 0) == 0.03125
    assert exact_mcnemar_p(8, 1) == pytest.approx(20 / 512)


def test_paired_difference_of_identical_outcomes_is_zero_with_an_interval():
    d = paired_difference([True, False, True], [True, False, True])
    assert d.value == 0.0
    assert d.discordant == 0
    assert not d.resolved
    assert "agreed on all 3" in d.detail


@pytest.mark.parametrize("n", [1, 3, 64, 400])
def test_no_discordant_pair_is_not_a_zero_width_interval(n):
    """Audit 2026-12-17 #3: one agreeing row gave 0.0000 ±0.0000, and a threshold of 0 passed.
    With no discordant pair the score interval's ends are ±z²/(n + z²)."""
    same = [True] * n
    d = paired_difference(same, same)
    edge = Z95**2 / (n + Z95**2)
    assert d.upper == pytest.approx(edge, abs=1e-9) and d.lower == pytest.approx(-edge, abs=1e-9)
    assert not d.resolved and d.as_dict()["ci95_rule"].startswith("Tango")


@pytest.mark.parametrize(
    ("a", "b"),
    [([True], [True]), ([True], [False]), ([True] * 3, [False] * 3), ([True] * 2, [True] * 2)],
)
def test_the_paired_interval_is_never_wider_than_one(a, b):
    # No difference of two proportions is outside [-1, 1].
    d = paired_difference(a, b)
    assert -1.0 <= d.lower <= d.value <= d.upper <= 1.0


# Tango's interval for (a_only - b_only) / n from R's PropCIs 1.x, `scoreci.mp(b, c, n)`, run in
# r-base on 2026-12-26; PropCIs reports (c - b) / n, so its b is `b_only` and its c `a_only`.
PROPCIS = [
    (2, 12, 50, -0.3447088242, -0.0611124277),
    (0, 4, 100, -0.0983707047, -0.0015268183),
    (4, 0, 100, 0.0015267563, 0.0983707619),
    (0, 5, 640, -0.0181566770, -0.0017994023),
    (3, 10, 300, -0.0516253905, 0.0002590241),
    (1, 1, 30, -0.1399779320, 0.1399779916),
    (0, 0, 600, -0.0063616633, 0.0063616633),
    (10, 30, 1000, -0.0335665488, -0.0080025542),
    (60, 40, 1000, 0.0004074609, 0.0401061261),
]


@pytest.mark.parametrize(("a_only", "b_only", "n", "low", "high"), PROPCIS)
def test_the_score_interval_is_r_propcis_scoreci_mp(a_only, b_only, n, low, high):
    from litetune.metrics import tango_interval

    got = tango_interval(a_only, b_only, n)
    assert got == pytest.approx((low, high), abs=1e-6)


def test_the_score_interval_is_ratesci_published_example():
    # ratesci's "Paired contrasts" vignette: c(1, 1, 7, 12), Tango score -0.5172 to -0.0260
    # around -0.2857, the difference (b - c) / n of its 21 pairs.
    from litetune.metrics import tango_interval

    low, high = tango_interval(1, 7, 21)
    assert (round(low, 4), round(high, 4)) == (-0.5172, -0.026)


def _old_upper(a_only: int, b_only: int, n: int) -> float:
    # The rule before the score interval: McNemar's half-width, floored at 3/n, capped at 1.
    half = min(max(Z95 * math.sqrt(a_only + b_only) / n, 3 / n), 1.0)
    return (a_only - b_only) / n + half


def _old_lower(a_only: int, b_only: int, n: int) -> float:
    half = min(max(Z95 * math.sqrt(a_only + b_only) / n, 3 / n), 1.0)
    return (a_only - b_only) / n - half


def test_a_gate_at_zero_and_whether_a_difference_is_resolved_are_as_before():
    from litetune.metrics import tango_interval

    cases = [(a, b, n) for n in (1, 2, 5, 30, 64) for a in range(n + 1) for b in range(n + 1 - a)]
    cases += [(a, b, 640) for a in range(0, 60) for b in range(0, 60)]
    # One to three rows, all won by the candidate: the old width was capped at 1, so
    # its upper end sat exactly on 0 and passed a gate at 0. Those are the only cases
    # whose verdict changes, and a gate does not pass on them now.
    capped = {(0, 1, 1), (0, 2, 2), (0, 3, 3)}
    for a, b, n in capped:
        assert _old_upper(a, b, n) == 0.0
        assert tango_interval(a, b, n)[1] > 0
    for a, b, n in cases:
        low, high = tango_interval(a, b, n)
        if (a, b, n) in capped:
            continue
        assert (high <= 0) == (_old_upper(a, b, n) <= 0), (a, b, n)
        assert (low > 0 or high < 0) == (_old_lower(a, b, n) > 0 or _old_upper(a, b, n) < 0), (
            a,
            b,
            n,
        )


def _false_pass(n: int, threshold: float, upper) -> float:
    """The exact chance a gate passes when the true cost is the threshold itself and the
    candidate wins no row: `a_only` ~ Binomial(n, threshold), `b_only` = 0."""
    total = 0.0
    for a in range(n + 1):
        chance = math.comb(n, a) * threshold**a * (1 - threshold) ** (n - a)
        if chance > 1e-15 and upper(a, 0, n) <= threshold:
            total += chance
    return total


@pytest.mark.parametrize(
    ("threshold", "n", "before"), [(0.01, 500, 0.1234), (0.02, 320, 0.1164), (0.05, 324, 0.0659)]
)
def test_a_positive_gate_passes_a_cost_at_its_threshold_at_its_nominal_rate(threshold, n, before):
    from litetune.metrics import tango_interval

    # Where the old rule passed most often on 300 to 1000 rows.
    assert _false_pass(n, threshold, _old_upper) == pytest.approx(before, abs=1e-4)
    for rows in range(300, 1001, 20):
        rate = _false_pass(rows, threshold, lambda a, b, m: tango_interval(a, b, m)[1])
        assert rate <= 0.026, (rows, rate)


# -- task metrics -----------------------------------------------------------


def _targets(names, args):
    return [ToolCall(n, a) for n, a in zip(names, args, strict=False)]


def test_operation_and_argument_accuracy_are_reported_separately():
    # The measured shape of conversion loss: the operation survives, the
    # arguments do not. A single exact-match number would hide which moved.
    targets = _targets(["open", "open"], [{"app": "maps"}, {"app": "mail"}])
    outputs = [
        "call:open{app:<escape>maps<escape>}",
        "call:open{app:<escape>music<escape>}",
    ]
    m = score(targets, outputs)
    assert m.name_accuracy.value == 1.0
    assert isinstance(m.argument_accuracy, Proportion)
    assert m.argument_accuracy.value == 0.5
    assert m.exact_match.value == 0.5


def test_exact_match_factorises_into_name_times_argument_accuracy():
    targets = _targets(["a", "a", "b", "b"], [{"x": "1"}, {"x": "2"}, {"x": "3"}, {"x": "4"}])
    outputs = [
        "call:a{x:<escape>1<escape>}",
        "call:a{x:<escape>9<escape>}",
        "call:b{x:<escape>3<escape>}",
        "call:zzz{x:<escape>4<escape>}",
    ]
    m = score(targets, outputs)
    assert isinstance(m.argument_accuracy, Proportion)
    assert m.exact_match.value == pytest.approx(m.name_accuracy.value * m.argument_accuracy.value)


def test_argument_accuracy_has_no_denominator_when_no_name_is_right():
    m = score(_targets(["a"], [{"x": "1"}]), ["call:b{x:<escape>1<escape>}"])
    assert isinstance(m.argument_accuracy, Unavailable)
    assert "no denominator" in m.argument_accuracy.reason


def test_unparseable_output_counts_against_the_parse_rate():
    m = score(_targets(["a", "a"], [{}, {}]), ["call:a{}", "I'd rather not."])
    assert m.parse_rate.value == 0.5
    assert m.exact_match.value == 0.5


def test_score_refuses_mismatched_inputs():
    with pytest.raises(ValueError):
        score(_targets(["a"], [{}]), ["call:a{}", "call:a{}"])


def test_quality_metrics_serialise_with_their_denominator_named():
    m: QualityMetrics = score(_targets(["a"], [{}]), ["call:a{}"])
    d = m.as_dict()
    assert d["exact_match"]["n"] == 1
    assert "operation name was correct" in d["argument_accuracy_denominator"]


def test_agreement_ignores_formatting_differences():
    a = ["call:x{p:<escape>1<escape>}", "call:y{}"]
    b = ["call:x{ p : <escape>1<escape> }", "call:z{}"]
    assert agreement(a, b).value == 0.5


def test_exact_text_scores_one_right_answer_and_claims_no_decomposition():
    """A task with one right string has nothing to split into name and arguments.

    Both are `Unavailable` rather than zero: a zero would read as a measurement
    of something, and there is nothing there to measure.
    """
    from litetune.metrics import Unavailable, score_exact_text

    metrics = score_exact_text(
        ["red", "blue", "green"],
        ["red\n", "  blue  ", "yellow"],
    )

    # Whitespace is forgiven; nothing else is.
    assert metrics.correct == (True, True, False)
    assert metrics.exact_match.value == pytest.approx(2 / 3)
    assert metrics.parse_rate.value == 1.0
    assert isinstance(metrics.name_accuracy, Unavailable)
    assert isinstance(metrics.argument_accuracy, Unavailable)


def test_a_scorer_refuses_rather_than_returning_a_degenerate_number():
    from litetune.metrics import score_exact_text

    with pytest.raises(ValueError, match="empty split"):
        score_exact_text([], [])
    with pytest.raises(ValueError, match="2 targets against 1 outputs"):
        score_exact_text(["a", "b"], ["a"])


def test_every_shipped_scorer_carries_its_own_name_and_meaning():
    """The manifest records which one ran; two manifests scored differently are
    not comparable, and nothing else in the file would say so."""
    from litetune.metrics import SCORERS

    assert set(SCORERS) == {"tool-call", "exact-text", "json-schema"}
    for key, scorer in SCORERS.items():
        assert scorer.name == key
        assert scorer.describes.startswith("correct means")


def test_the_statistics_below_a_scorer_do_not_know_the_task():
    """The claim the whole design rests on, asserted rather than assumed.

    `paired_difference` consumes the per-example booleans and nothing else, so
    a tool-call run and an exact-text run with the same hit pattern must produce
    the same difference, interval and verdict. If that ever stops being true,
    swapping the scorer stops being safe.
    """
    from litetune.metrics import SCORERS, paired_difference, score_exact_text

    # Same pattern of agreement, reached two different ways.
    text_a = score_exact_text(["x"] * 8, ["x"] * 6 + ["no", "no"])
    text_b = score_exact_text(["x"] * 8, ["x"] * 4 + ["no"] * 4)
    assert text_a.correct == (True,) * 6 + (False, False)
    assert text_b.correct == (True,) * 4 + (False,) * 4

    difference = paired_difference(text_a.correct, text_b.correct)
    assert difference.value == pytest.approx(2 / 8)
    assert difference.discordant == 2
    assert difference.method == "paired (Tango score)"
    # It reports the interval and the verdict without ever asking what the task
    # was -- which is the property that makes swapping the scorer safe.
    assert "does not resolve" in difference.detail
    assert SCORERS["tool-call"].name == "tool-call"


# -- the terminator vocabulary ----------------------------------------------


def test_every_stop_token_a_family_declares_is_a_terminator_here():
    """`models.RULES` establishes a family's stop token from evidence;
    `TERMINATORS` is where scoring learns to ignore it. Nothing linked them, so
    a family added there with a marker missing here silently reproduced the
    0.0000 defect -- which is what FunctionGemma's `<start_function_response>`
    did until this was written down.
    """
    from litetune import models

    declared = {token for rules in models.RULES for token in rules.extra_stop_tokens}
    assert declared, "no family declares a stop token; this test has stopped testing anything"
    assert declared <= set(TERMINATORS), sorted(declared - set(TERMINATORS))


def test_the_vocabulary_lists_every_marker_a_supported_family_uses():
    """Spelled out rather than parametrised over `TERMINATORS`, because a test
    that iterates the thing under test cannot notice a deletion: removing an
    entry removes its own case and the suite stays green. Each string here is a
    family that would silently go back to scoring 0.0000 without it.
    """
    for marker, family in [
        ("<eos>", "Gemma, and the tokenizer default for most others"),
        ("<end_of_turn>", "Gemma chat templates"),
        ("</s>", "Mistral and Llama-2"),
        ("<|im_end|>", "ChatML: Qwen and everything that copied it"),
        ("<|endoftext|>", "GPT-2 lineage"),
        ("<|eot_id|>", "Llama-3"),
        ("<|end_of_text|>", "Llama-3 raw completions"),
        ("<|end|>", "Phi-3 and Phi-4"),
        ("<start_function_response>", "FunctionGemma, per models.RULES"),
        ("<turn|>", "Gemma 4 chat templates, per models.RULES"),
        ("<|tool_response>", "Gemma 4 after a tool call, per models.RULES"),
    ]:
        assert marker in TERMINATORS, f"{marker} ({family}) is no longer trimmed"
    # `test_a_reference_whose_terminator_is_unknown_is_not_a_conversion_cost`
    # (test_verify.py) depends on this marker staying unrecognised.
    assert "<|assistant_end|>" not in TERMINATORS


@pytest.mark.parametrize("terminator", TERMINATORS)
def test_each_terminator_comes_off_the_end_and_only_the_end(terminator):
    """Every entry in the vocabulary comes off the end, comes off however many
    times it repeats, and is left alone anywhere else -- a marker in the
    middle of a generation is content, not termination.
    """
    from litetune.metrics import trim_terminator

    assert trim_terminator(f"answer{terminator}") == "answer"
    assert trim_terminator(f"answer{terminator}{terminator}") == "answer"
    assert (
        trim_terminator(f"say {terminator} then stop{terminator}") == f"say {terminator} then stop"
    )


def test_strip_terminators_reports_markers_in_text_order():
    """`markers` lists innermost first -- the order the markers appear in the
    text, not the order stripping removes them (which is outermost first).
    """
    from litetune.metrics import _strip_terminators

    assert _strip_terminators("a</s><eos>") == ("a", ("</s>", "<eos>"))
    assert _strip_terminators("label_3<end_of_turn>\n<eos>") == (
        "label_3",
        ("<end_of_turn>", "<eos>"),
    )
    assert _strip_terminators("a") == ("a", ())
    assert _strip_terminators("<eos>") == ("", ("<eos>",))


def test_stacked_terminators_separated_by_whitespace_all_come_off():
    """A chat-template close and the tokenizer's own EOS, separated by a newline.

    Constructed, not observed: measured against the real checkpoints, both
    supported families carry their template close in `eos_token_id`, so
    generation stops there and returns one marker. The stack belongs to a
    family whose eos set excludes its own close, where generation runs past it
    -- and this tool is used on models it has no rules for. A mutation
    dropping the inner `.strip()` between removals survived the whole suite;
    this pins the newline coming off too.
    """
    from litetune.metrics import terminators_trimmed, trim_terminator

    text = "label_3<end_of_turn>\n<eos>"
    assert trim_terminator(text) == "label_3"
    assert terminators_trimmed(text) == 2


def test_a_terminator_followed_by_trailing_whitespace_still_comes_off():
    """The outer twin of `test_stacked_terminators_separated_by_whitespace_all_come_off`:
    that test pins the `.strip()` *between* removals; this one pins the first
    `.strip()`, before any marker has come off at all. Mutating
    `out = text.strip()` to `out = text` passes the whole suite unnoticed,
    because every existing fixture puts its marker at the very end of the
    string with nothing trailing it. `trim_terminator("<eos>\\n")` would then
    return `"<eos>\\n"` instead of `""`, so a model that emits nothing but its
    terminator plus a trailing newline stops being caught by
    `liveness.non_empty_check` (`max_empty_share = 0.0`), and any generation
    ending `<eos>\\n` scores 0 on every row under `exact-text` -- the exact
    0.0000 defect this branch exists to fix, one newline away.
    """
    from litetune.metrics import terminators_trimmed, trim_terminator

    assert trim_terminator("label_3<end_of_turn>\n<eos>\n") == "label_3"
    assert terminators_trimmed("answer<eos>  \n") == 1
    assert reproduces_target("positive", "positive<eos>\n")


def test_exact_text_holds_a_target_to_its_own_markers_and_forgives_the_decoders():
    """One assertion per branch of the contract: a target's own trailing
    markers are part of the answer and must be reproduced; anything a
    generation carries beyond them is a decoder's convention and is ignored.
    """
    from litetune.metrics import score_exact_text

    def hit(target: str, output: str) -> bool:
        return score_exact_text([target], [output]).correct[0]

    assert hit("positive", "positive<eos>")  # plain target: decoder EOS is forgiven
    assert hit("<b>x</s>", "<b>x</s><eos>")  # target's marker kept, decoder EOS beyond it forgiven
    assert hit("<b>x</s>", "<b>x</s>")  # target's own marker reproduced exactly
    assert not hit("<b>x</s>", "<b>x")  # target's own marker dropped: wrong
    assert not hit("<b>x</s>", "<b>x<eos>")  # decoder EOS is not the target's own marker
    assert not hit("</s>", "")  # empty output cannot reproduce a marker-only target
    assert not hit("</s>", "<eos>")  # a different marker is not the target's marker
    assert hit("a b", "a  b<eos>")  # whitespace collapsed, decoder EOS forgiven
    # The template's close (<end_of_turn>) sits in front of the target's own
    # marker rather than in place of it, so the target's <eos> is still among
    # the generation's markers. Constructed: measured, both supported families
    # stop at their close and never reach the eos.
    assert hit("x<eos>", "x<end_of_turn>\n<eos>")
    assert not hit("x<eos><eos>", "x<eos>")  # multiplicity: target needs two, generation has one
    assert hit("x<eos>", "x<eos><eos>")  # target needs one; a second beyond it is forgiven


def test_agreement_and_exact_text_share_one_whitespace_rule():
    """Label-free `agreement` and labelled `score_exact_text` must collapse
    whitespace the same way, or the two could disagree about what counts as
    the same answer on the very same pair of outputs.
    """
    from litetune.metrics import score_exact_text

    assert agreement(["a b"], ["a  b"]).value == 1.0
    assert score_exact_text(["a b"], ["a  b"]).exact_match.value == 1.0


def test_whitespace_is_collapsed_on_the_targets_side_too():
    """The test above only ever puts the extra whitespace on the output side,
    and every fixture target elsewhere in this file is single-spaced, so
    weakening `same_answer` from `" ".join(target_core.split()) == ...` to
    `target_core == ...` passes the whole suite. A held-out target with an
    internal double space would then score 0 forever, contradicting the
    scorer's own docstring, which claims whitespace is "collapsed... on both
    sides".
    """
    from litetune.metrics import score_exact_text

    assert score_exact_text(["a  b"], ["a b<eos>"]).exact_match.value == 1.0


def test_terminators_trimmed_counts_what_trimming_hides():
    from litetune.metrics import terminators_trimmed

    assert terminators_trimmed("answer") == 0
    assert terminators_trimmed("answer<eos>") == 1
    assert terminators_trimmed("answer" + "<eos>" * 7) == 7


def test_the_terminators_trimmed_docstring_reports_the_measured_count():
    """A pure comment, not a runtime value -- pinned by reading `metrics.py`'s
    own source, the same way `test_verify.py` pins the reference-generate
    comment and `test_tune.py` pins `DEFAULT_DTYPE`'s. The docstring used to
    claim "a healthy gemma-3 run reports 2"; measured, gemma-3-270m-it and
    functiongemma-270m-it both carry their template's close in
    `eos_token_id`, so generation halts there and a healthy run reports 1
    (`test_a_healthy_gemma_reference_is_not_refused` pins the mechanism;
    MEASUREMENTS.md's 20 base generations all end in `<end_of_turn>` alone).
    """
    import inspect

    import litetune.metrics as metrics_module

    source = inspect.getsource(metrics_module)
    assert "a healthy gemma-3 run reports 2" not in source
    assert "a healthy run reports 1" in source


def test_score_exact_texts_docstring_states_that_order_matters():
    """The rule is a subsequence, not a bag -- `<eos></s>` and `</s><eos>` are
    different endings -- so a docstring reading "wherever it sits" is wrong,
    the same defect `reproduces_target`'s own docstring was already free of.
    """
    from litetune.metrics import score_exact_text

    doc = score_exact_text.__doc__ or ""
    assert "wherever it sits" not in doc
    assert "in the same order" in doc


def test_the_order_of_the_markers_a_target_ends_with_is_part_of_the_answer():
    """`<eos></s>` and `</s><eos>` are different endings.

    The generation's markers have to contain the target's *as a subsequence*,
    not as a bag. A `Counter` or a set would call these two equal, which would
    let a model that closed its turn in the wrong order score correct -- while
    a subsequence still forgives what the decoder inserts around the target's
    own markers, which is the reason any of this is forgiven at all.
    """
    assert reproduces_target("x<eos></s>", "x<eos></s>")
    assert not reproduces_target("x<eos></s>", "x</s><eos>")
    # The forgiveness the subsequence keeps: the chat template's close sits in
    # front of the target's own marker rather than in place of it.
    assert reproduces_target("x<eos>", "x<end_of_turn>\n<eos>")
    assert not reproduces_target("x<eos><eos>", "x<eos>")


@pytest.mark.parametrize("trailing_markers", ["", "<eos>", "<end_of_turn>\n<eos>"])
def test_a_bare_target_scores_the_same_as_the_rule_it_replaced(trailing_markers):
    """MEASUREMENTS.md's equivalence claim: the shipped rule leaves banking77's
    figures unchanged "because these targets are bare labels carrying no
    marker, the case in which the two rules are the same function".

    For a target with no marker of its own, `reproduces_target`'s marker
    condition (`all(... for wanted in target_markers)`) is vacuously true no
    matter what the generation carries, so the whole function reduces to
    `same_answer` -- exactly what `comparable_form` (the trim-both-sides rule
    `agreement`/`divergence` actually ship with) gives, since trimming a
    target that has no marker changes nothing. This compares two independent,
    already-shipped functions rather than one against a copy of itself, at 0,
    1 and 2 trailing markers on the generation -- the counts the two rules
    could in principle disagree over.
    """
    from litetune.metrics import comparable_form

    target = "label_3"
    output = target + trailing_markers

    old_rule_agrees = comparable_form(target) == comparable_form(output)
    assert reproduces_target(target, output) is True
    assert reproduces_target(target, output) == old_rule_agrees


def test_a_marked_target_is_where_the_two_rules_can_disagree():
    """The equivalence above is tautological on its own: for a bare target,
    `comparable_form` strips every trailing marker off both sides before
    comparing, so `old_rule_agrees` is `True` for all three parametrisations
    regardless of what `reproduces_target` does, and the test could not fail
    if `reproduces_target` always returned `True`.

    Give the target its own marker and drop that marker from the generation
    entirely -- not merely reorder it -- and the two rules split:
    `comparable_form` still strips it from both sides and calls this the same
    answer, while `reproduces_target` requires the target's own marker to be
    reproduced and does not. This is the case the test above never has an
    opportunity to exercise, and it is what makes that one non-tautological
    by comparison: an implementation that always agreed with `comparable_form`
    would fail here.
    """
    from litetune.metrics import comparable_form

    target = "label_3<eos>"
    output = "label_3"

    assert comparable_form(target) == comparable_form(output)
    assert reproduces_target(target, output) is False


def test_the_vocabulary_cannot_contain_an_empty_or_nested_marker():
    """Two invariants `_strip_terminators` depends on and nothing enforces.

    An empty entry would make the stripper loop forever: `out[:-0]` is `""`,
    so `out.endswith("")` is always true and the removal never terminates. A
    marker that is a suffix of another (say `"eos>"` alongside `"<eos>"`) would
    make the reported core -- and therefore `reproduces_target` -- depend on
    which one `TERMINATORS` happens to try first, since the shorter one would
    strip first and leave the rest of the longer one behind as content.
    Neither is triggered here; both are just true of every entry, always.
    """
    assert all(marker for marker in TERMINATORS), "an empty entry would hang _strip_terminators"
    for marker in TERMINATORS:
        others = [other for other in TERMINATORS if other != marker]
        assert not any(
            marker.endswith(other) for other in others
        ), f"{marker!r} is a suffix of another entry: order-dependent stripping"


# ---------------------------------------------------------------------------
# Reasoning, removed the same way on both sides
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "answer"),
    [
        # `litert-lm run` 0.16.1 on Qwen3-0.6B, spacing as it printed it: the
        # thought channel ahead of the answer, a space inside each marker.
        ("[thought] \nThe user wants a label.\n [/thought]\n\n\nlabel_3", "label_3"),
        # The transformers reference, decoded with special tokens kept.
        ("<think>\nThe user wants a label.\n</think>\n\nlabel_3", "label_3"),
        # What Qwen3's chat template emits when thinking is disabled.
        ("<think>\n\n</think>\n\nlabel_3", "label_3"),
        # A template that opened the block in the prompt, as Qwen3-4B-Thinking-2507's does.
        ("the user wants a label.\n</think>\n\nlabel_3", "label_3"),
        # A closing marker at the very start: an empty reasoning block the template opened.
        ("</think>\n\nlabel_3", "label_3"),
        # Everything through the last close, which is where Qwen3's own parser cuts.
        ("<think>a</think>\n<think>b</think>\nlabel_3", "label_3"),
    ],
)
def test_a_leading_reasoning_block_comes_off(text, answer):
    assert strip_reasoning(text) == answer
    assert carries_reasoning(text)


@pytest.mark.parametrize(
    "text",
    [
        "label_3",
        "  label_3\n",
        "<think>the generation ran out while still reasoning",
        "[thought] \nthe runtime stopped at the token limit",
    ],
)
def test_anything_else_is_scored_exactly_as_it_was(text):
    assert strip_reasoning(text) == text
    assert not carries_reasoning(text)


def test_only_reasoning_that_opened_and_never_closed_counts_as_unclosed():
    assert reasoning_unclosed("  <think>\nthe generation ran out")
    assert reasoning_unclosed("[thought] \nthe runtime stopped")
    assert not reasoning_unclosed("label_3")
    # An opening marker after the answer did not open the generation's reasoning.
    assert not reasoning_unclosed("label_3 <think>")
    assert not reasoning_unclosed("<think>done</think>label_3")


@pytest.mark.parametrize(
    "text, after",
    [
        (f"{START}call:f{{}}{END} and more", " and more"),
        # An end marker with no start marker before it is text the runtime
        # keeps, not the end of a block: `RE2::Consume` stops at the last pair.
        (f"{START}call:f{{}}{END} prose {END}", f" prose {END}"),
        (f"{START}call:f{{}}{END}", ""),
        ("no markers here", "no markers here"),
        (f"{START}call:f{{}}", f"{START}call:f{{}}"),
    ],
)
def test_the_text_a_reply_keeps_after_its_calls(text, after):
    assert text_after_the_calls(text) == after


def test_equal_calls_hash_alike():
    """A number the runtime hands back as a double is the integer it equals,
    and a set of the two holds one call."""
    assert len({ToolCall("f", {"x": 7}), ToolCall("f", {"x": 7.0})}) == 1


# -- a resolved conversion cost is said loudly --------------------------------


def test_a_resolved_cost_earns_a_limitation_naming_metric_value_and_interval():
    from litetune.metrics import COST_RESOLVED, paired_difference, resolved_cost_limitation

    cost = paired_difference([True] * 100, [True] * 80 + [False] * 20)
    text = resolved_cost_limitation(cost, candidate="LiteRT int4", metric="task success")
    assert text == (
        f"{COST_RESOLVED}: LiteRT int4 loses 0.2000 of task success (95 % interval "
        f"[{cost.lower:+.4f}, {cost.upper:+.4f}], n=100, 20 discordant) — not a drop-in replacement"
    )
    where = resolved_cost_limitation(cost, candidate="c", metric="m", where=" in draw 2")
    assert where is not None and "20 discordant) in draw 2 — not" in where


def test_an_unresolved_cost_or_a_resolved_improvement_earns_none():
    from litetune.metrics import paired_difference, resolved_cost_limitation

    better = paired_difference([True] * 80 + [False] * 20, [True] * 100)
    assert better.resolved and better.value < 0
    assert resolved_cost_limitation(better, candidate="c", metric="m") is None
    unresolved = paired_difference([True] * 99 + [False], [True] * 98 + [False, True])
    assert not unresolved.resolved
    assert resolved_cost_limitation(unresolved, candidate="c", metric="m") is None
    edge = replace(unresolved, value=0.02, low_end=0.0, high_end=0.04)
    assert resolved_cost_limitation(edge, candidate="c", metric="m") is None
    assert resolved_cost_limitation(replace(edge, low_end=0.0001), candidate="c", metric="m")


def test_a_resolved_cost_shows_the_interval_it_was_resolved_on():
    # 5 of 640 rows lost and none won: [+0.0018, +0.0182] excludes zero, where
    # value ± ci95, 0.0078 ± 0.0103, would read as reaching below it.
    from litetune.metrics import paired_difference, resolved_cost_limitation

    cost = paired_difference([True] * 5 + [True] * 635, [False] * 5 + [True] * 635)
    assert cost.resolved and cost.value - cost.ci95 < 0 < cost.lower
    text = resolved_cost_limitation(cost, candidate="c", metric="m")
    assert text is not None and "±" not in text
    assert f"95 % interval [{cost.lower:+.4f}, {cost.upper:+.4f}]" in text
    assert "lies outside zero" in cost.detail and "±" not in cost.detail
    assert f"[{cost.lower:+.4f}, {cost.upper:+.4f}]" in cost.detail


def test_a_paired_interval_is_shown_by_its_ends_and_any_other_by_its_half_width():
    from litetune.metrics import interval_text, paired_difference

    shown = paired_difference([True] * 4 + [True] * 396, [False] * 4 + [True] * 396).as_dict()
    assert interval_text(shown) == f"[{shown['low']:+.4f}, {shown['high']:+.4f}]"
    assert interval_text({"value": 0.1, "ci95": 0.02}) is None
    assert interval_text({"low": True, "high": 0.1}) is None


@pytest.mark.parametrize("n", range(1, 400))
def test_the_rows_a_gate_needs_agree_with_the_interval_on_a_threshold_that_is_an_end(n):
    from litetune.metrics import rows_to_resolve, tango_interval

    # A threshold exactly at n rows' end: the closed form alone was a row off on some.
    threshold = tango_interval(0, 0, n)[1]
    need = rows_to_resolve(threshold)
    assert need is not None and tango_interval(0, 0, need)[1] <= threshold
    assert need == 1 or tango_interval(0, 0, need - 1)[1] > threshold


def test_ci95_is_the_larger_side_and_the_manifest_keeps_both_ends():
    from litetune.metrics import paired_difference, rows_to_resolve

    d = paired_difference([True] * 100, [False] * 4 + [True] * 96)
    assert d.value - d.ci95 <= d.lower and d.upper <= d.value + d.ci95
    assert d.ci95 == pytest.approx(max(d.upper - d.value, d.value - d.lower))
    shown = d.as_dict()
    assert (shown["low"], shown["high"]) == (
        pytest.approx(d.lower, abs=1e-6),
        pytest.approx(d.upper, abs=1e-6),
    )
    assert rows_to_resolve(1.0) == 1 and rows_to_resolve(2.0) == 1


def test_samples_of_different_lengths_are_not_paired():
    from litetune.metrics import paired_difference

    with pytest.raises(ValueError, match="1 outcomes against 2: not the same examples"):
        paired_difference([True], [True, False])
    with pytest.raises(ValueError, match="0 outcomes against 1"):
        paired_difference([], [True])


def test_an_unpaired_cost_names_no_discordant_count():
    from litetune.metrics import Difference, resolved_cost_limitation

    cost = Difference(value=0.3, ci95=0.1, n_a=50, n_b=60, detail="")
    text = resolved_cost_limitation(cost, candidate="c", metric="m")
    assert text is not None and "n=50)" in text and "discordant" not in text


def test_the_warnings_are_split_from_the_notes_and_marked():
    from litetune.metrics import COST_RESOLVED, cost_warnings, warning_lines

    limitations = ["a note", f"{COST_RESOLVED}: x", 3, "another"]
    assert cost_warnings(limitations) == ([f"{COST_RESOLVED}: x"], ["a note", "another"])
    assert cost_warnings(None) == ([], [])
    assert warning_lines(limitations) == [f"  ⚠ {COST_RESOLVED}: x"]


@pytest.mark.parametrize(
    ("threshold", "rows"), [(0.01, 381), (0.05, 73), (0.02, 189), (0.5, 4), (0.007, 545)]
)
def test_the_rows_a_cost_gate_needs_are_where_an_agreeing_interval_reaches_it(threshold, rows):
    from litetune.metrics import paired_difference, rows_to_resolve

    assert rows_to_resolve(threshold) == rows
    agreeing = [True] * rows
    assert paired_difference(agreeing, agreeing).upper <= threshold
    fewer = [True] * (rows - 1)
    assert paired_difference(fewer, fewer).upper > threshold


@pytest.mark.parametrize("threshold", [2.2e-308, 4.4e-308, 1e-307, 1e-200])
def test_a_tiny_gate_gets_its_closed_form_row_count_without_an_overflow(threshold):
    from litetune.metrics import rows_to_resolve

    need = rows_to_resolve(threshold)
    assert need is not None and need == math.ceil(Z95 * Z95 * (1 - threshold) / threshold)


@pytest.mark.parametrize(
    ("threshold", "rows", "said"),
    [(0.01, 380, "needs at least 381 rows to pass, and this split has 380"), (0.01, 381, None)],
)
def test_a_straddle_on_too_few_rows_says_how_many_a_gate_needs(threshold, rows, said):
    from litetune.metrics import rows_short_of

    note = rows_short_of(threshold, rows)
    assert (said in note) if said else note == ""
    assert "with no episode" in rows_short_of(threshold, 10, "episodes")


@pytest.mark.parametrize("threshold", [0.0, -0.1, float("nan"), 1e-310])
def test_no_rows_resolve_a_gate_no_interval_can_be_under(threshold):
    from litetune.metrics import rows_to_resolve

    assert rows_to_resolve(threshold) is None


def test_a_candidate_better_than_its_reference_can_pass_on_fewer_rows():
    from litetune.metrics import paired_difference, rows_to_resolve

    reference = [True] * 95 + [False] * 5
    candidate = [True] * 100
    cost = paired_difference(reference, candidate)
    assert cost.upper <= 0.01 and 100 < rows_to_resolve(0.01)


def test_a_list_argument_is_text_on_the_text_path_and_a_list_on_the_tool_path():
    from litetune.metrics import parse_call, score, score_parsed

    target = ToolCall.from_target({"name": "f", "args": {"xs": [1, 2]}})
    text = "<start_function_call>call:f{xs:<escape>[1, 2]<escape>}<end_function_call>"
    # `parse_call` reads no array: on the text path the string is the only way to say it.
    assert parse_call(text) is not None and parse_call(text).raw == {"xs": "[1, 2]"}
    assert score([target], [text]).exact_match.value == 1.0
    # The tool path's parser reads arrays, so there the string is another answer.
    assert score_parsed([target], [parse_call(text)]).exact_match.value == 0.0
    listed = ToolCall.from_target({"name": "f", "args": {"xs": [1, 2]}})
    assert score_parsed([target], [listed]).exact_match.value == 1.0


@pytest.mark.parametrize("args", [[], "", 0, False])
def test_a_target_whose_args_are_not_an_object_is_refused_even_when_empty(args):
    with pytest.raises(ValueError, match="'args' must be an object"):
        ToolCall.from_target({"name": "f", "args": args})


@pytest.mark.parametrize("target", [{"name": "f"}, {"name": "f", "args": None}])
def test_a_target_with_no_args_is_a_call_with_none(target):
    assert ToolCall.from_target(target).args == {}
