import os

import olmes_measure
import pytest
from language_model_evaluation import definition, paloma

from evaluation import (ANSWERED, CATEGORIES, DEFINITION, OVERLAP, READ, SELECTION, TEXT, answered, improvement,
                        read)
from olmes import SUITES


def test_the_lines_definition_is_the_part_of_the_larger_one_and_names_what_the_data_directory_holds():
    assert DEFINITION["within"] == "knowledge-en-2" and DEFINITION["olmes"]["per_task"] == 100
    assert CATEGORIES == (*ANSWERED, *READ) and len(ANSWERED) == 5 and len(READ) == 7
    for artifact in (SELECTION, TEXT, OVERLAP):
        olmes_measure.check(os.path.join("data", artifact))


def test_the_three_qa_categories_hold_every_task_of_the_qa_suite_once():
    groups, _, tasks = olmes_measure.read_selection(os.path.join("data", SELECTION))
    counted = {category: [task for member in parts["olmes"]
                          for task in (list(*member.values()) if isinstance(member, dict)
                                       else olmes_measure.leaves(groups, member))]
               for category, parts in DEFINITION["categories"].items() if "olmes" in parts}
    assert {category: len(counted[category]) for category in ("stem_qa", "nonstem_qa", "gen_qa")} == \
        {"stem_qa": 27, "nonstem_qa": 47, "gen_qa": 9}
    everything = [task for category in ("stem_qa", "nonstem_qa", "gen_qa") for task in counted[category]]
    assert sorted(everything) == sorted(olmes_measure.leaves(groups, next(iter(SUITES))))


def test_a_category_scores_the_mean_of_its_members_with_mmlu_in_four_parts_and_math_and_code_as_their_suites():
    groups, _, tasks = olmes_measure.read_selection(os.path.join("data", SELECTION))
    bpb = {task for suite in SUITES for task in olmes_measure.leaves(groups, suite)}
    scores = {task: 1.0 for task in bpb}
    scores["mmlu_astronomy:rc:bpb::olmes"] = 19.0       # one of MMLU's 18 STEM subjects, one of stem_qa's nine members
    scores["mbpp:3shot:bpb::none"] = 4.0                # one of the code suite's three members
    scores["minerva_math_algebra:bpb::olmes"] = 8.0     # one of the math suite's seven tasks
    found = answered(groups, scores)
    assert list(found) == list(ANSWERED)
    assert found["stem_qa"] == pytest.approx(1 + (19 - 1) / 18 / 9)
    assert found["nonstem_qa"] == pytest.approx(1.0) and found["gen_qa"] == pytest.approx(1.0)
    _, math_suite, code_suite = SUITES
    suites = olmes_measure.suite_scores(olmes_measure.reached(groups, list(SUITES)), scores)
    assert found["math"] == pytest.approx(2.0) == pytest.approx(suites[math_suite])
    assert found["code"] == pytest.approx(2.0) == pytest.approx(suites[code_suite])
    del scores["mmlu_astronomy:rc:bpb::olmes"]  # a reserve lacks the tasks that have no other question
    with pytest.raises(ValueError, match="does not hold"):
        answered(groups, scores)
    assert answered(groups, scores, partial=True)["stem_qa"] == pytest.approx(1.0)


def test_the_text_in_the_data_directory_holds_every_member_of_the_categories_that_are_read():
    domains = {f"{source}/{name}": 2.0 for source, name in paloma.files(os.path.join("data", TEXT))}
    assert len(domains) == 433 and read(domains) == pytest.approx({category: 2.0 for category in READ})
    assert READ == (*definition.members(DEFINITION), "text")


def test_paloma_aggregate_weighs_each_domain_by_its_bytes_in_the_validation_text_whole():
    domains = {f"{source}/{name}": 2.0 for source, name in paloma.files(os.path.join("data", TEXT))}
    sizes = DEFINITION["domain_bytes"][DEFINITION["paloma"]["whole"]]
    found = read(dict(domains, **{"ptb/ptb": 102.0}))  # Penn Treebank alone a hundred bits more per byte
    assert found["news"] == 102.0
    assert found["text"] == pytest.approx(2.0 + 100.0 * sizes["ptb/ptb"] / sum(sizes.values()))
    assert sizes["ptb/ptb"] / sum(sizes.values()) < 0.003


def test_a_candidate_improves_on_the_standing_by_its_categories_rates_with_paloma_aggregate_as_all_the_answers():
    standing = {category: 2.0 for category in CATEGORIES}
    assert len(CATEGORIES) == 12
    candidate = dict(standing, text=1.0, code=2.2)  # what is read half as many bits, one answered a tenth more
    assert improvement(candidate, standing) == pytest.approx((5 * 0.5 - 0.1) / 10)
    assert improvement(dict(standing, web=1.0), standing) == 0  # a kind of text is shown and decides nothing
    assert improvement(standing, standing) == 0
