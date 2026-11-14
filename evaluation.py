"""The evaluation that this line measures by: a definition of language-model-evaluation, under its name.

language-model-evaluation (pinned in pyproject.toml) holds what the language-model projects share: the tools that
measure OLMES and Paloma as their publishers define them and that find the documents that overlap them, and the
definitions that projects adopt. This line adopts NAME: the eleven categories that count equally, five of what a model
answers (from OLMES) and six of what it reads (from Paloma), on a part of the larger definition's data that a CPU
reads at every measurement: a hundred questions of each task and a fixed part of Paloma's validation text. A result
of the larger definition, which measures every question and all of the text, compares with this line's on that part.

The definition names its artifacts by what they hold; this line keeps them in its data directory:

    python -m language_model_evaluation.definition make knowledge-en-part-1 data REQUESTS_DIR   # HF_TOKEN for Paloma

SELECTION and TEXT are what every measurement reads. RESERVE and TEXT_RESERVE are kept aside: no ordinary decision
looks at them, and they are read at milestones alone, to see whether what got better on the selection and the text got
better on questions and text that nothing was fitted to. OVERLAP tells the documents that hold the evaluation's
questions or text, which no source hands out (stream.py).
"""
from language_model_evaluation import definition

NAME = "knowledge-en-part-1"
DEFINITION = definition.load(NAME)
REQUESTS = DEFINITION["olmes"]["requests"]
SELECTION = DEFINITION["olmes"]["selection"]
RESERVE = DEFINITION["olmes"]["reserve"]["selection"]
TEXT = DEFINITION["paloma"]["text"]
TEXT_RESERVE = DEFINITION["paloma"]["reserve"]["text"]
OVERLAP = DEFINITION["overlap"]["artifact"]
# The categories that judge a configuration: those of what a model answers, those of what it reads, and all eleven.
ANSWERED = tuple(category for category, parts in DEFINITION["categories"].items() if "olmes" in parts)
READ = tuple(category for category, parts in DEFINITION["categories"].items() if "paloma" in parts)
CATEGORIES = definition.categories(DEFINITION)


def answered(groups, scores, partial=False):
    """The BPB of each category of what a model answers (ANSWERED), from each task's score and the groups in which
    a selection holds the suites' tasks; a reserve is `partial`: it lacks the tasks that have no other question."""
    return definition.answered(DEFINITION, groups, scores, partial)


def read(domains, partial=False):
    """The BPB of each category of what a model reads (READ), from each of Paloma's domains' ({SOURCE/DOMAIN: BPB});
    the reserve's text is `partial`: Paloma's test text has no books of Dolma's."""
    return definition.read(DEFINITION, domains, partial)


def improvement(scores, standing):
    """The mean of the categories' rates of improvement of `scores` on `standing` ({category: BPB}): what decides
    whether a candidate takes the standing configuration's place, which it does when this is positive."""
    return definition.improvement(DEFINITION, scores, standing)
