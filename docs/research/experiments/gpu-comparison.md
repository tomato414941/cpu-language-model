# CPU and GPU models on the same English questions and text

How close does the 128-hour CPU model come to a model trained for one hour on an RTX 5090? On 2026-11-29 we compared their saved predictions and those of a larger public model. The measure is bits per UTF-8 byte of the correct answer or text. Lower is better.

| Matched items | CPU alone | CPU with corpus index | RTX 5090, 1 hour | llm-jp-3-980m |
|---|---:|---:|---:|---:|
| STEM questions | 1.976 | 1.930 | 1.709 | 1.231 |
| Non-STEM questions | 1.775 | 1.731 | 1.410 | 0.923 |
| Generation questions | 1.436 | 1.431 | 1.156 | 0.850 |
| Math | 1.065 | 1.064 | 0.807 | 0.887 |
| Code | 1.225 | 1.214 | 0.758 | 0.724 |
| Paloma text | 1.517 | 1.490 | 1.289 | 1.031 |

## Models

- Both CPU columns use the same hybrid-pairs checkpoint, width 384 with 8 layers and the v2x16k tokenizer. It learned from 1,657M tokens on four vCPUs in 128 hours, before the changes from the loop in late November. The second column adds the four-source corpus index used when writing (1.6B tokens, prior 0.1). [Training run](training-length.md#width-384-with-8-layers-128-hours) and [index](writing.md#later-models-in-the-form-that-writes).
- The RTX 5090 model, `5090-v3-clean`, learned from 907M tokens in one training hour. It also reads precomputed count tables from additional FineWeb, FineMath and code data. Building those tables falls outside the training hour. The timing and scores describe each model with its own training data and recipe. [Run](https://github.com/tomato414941/language-model-research/blob/3563e47e30907c52a82629446209d619fbccbff8/docs/research/runs.md#5090-line-by-the-eleven-categories) and [configuration](https://github.com/tomato414941/language-model-research/blob/1424b1a11731b09795daab965b237fc336db1cc6/configs/research-5090-v3.py).
- The public reference is the base llm-jp-3-980m model (revision `37f7893`), trained on 2.1 trillion tokens. [Model card](https://huggingface.co/llm-jp/llm-jp-3-980m#model-details) and [evaluation record](https://github.com/tomato414941/language-model/blob/5bda6fbb043ae68e7337f124d2a94e51351dd2f4/docs/results.md).

## Matching the records

All three question selections use OLMES requests `74552645d81c7ad6`. We matched task and document ID, using each selection's sampling seed to identify the questions in score order. The selection IDs are `05cd62cea5a690b1` (CPU), `e7262d6cf354f75d` (RTX) and `9cdff53494774752` (llm-jp).

The RTX model covered all 10,900 questions in the CPU selection. The public model covered 10,896 of them across all 109 tasks. We used those 10,896 for every column, leaving out DROP 8322, HellaSwag 9995, LAMBADA 5118 and MedMCQA 4161. We recomputed the CPU answer scores with `olmes_measure.question_values` and kept the evaluation's task and category weights.

For Paloma, we matched complete validation documents byte for byte against the originals. All three records covered 12,042 identical documents in 210 of the CPU selection's 433 domains, totaling 5,892,535 of its 16,257,126 bytes. We summed bits and bytes over those documents for the text row. The project's full text score weights domains. As a check, we reconstructed document scores from the CPU windows and reproduced the saved question and text scores for both CPU columns on the full selection.

These SHA-256 prefixes identify the scored files used in the comparison.

- `score-w384l8-128h/knowledge-en-2/selection-rows.json` (`b6f9cd2c146b1558`), with CPU window byte counts from `in/model.pt` in the same run.
- `5090-v3-clean-2/results/items.json.gz` (`f486f70d0dac723f`).
- `measure-llm-jp-3-980m/results/knowledge-llm-jp-3-980m.json` (`49454ec2cd1a3aef`).

## Findings

- The one-hour RTX model uses 13.5% fewer bits on the matched text than the CPU model with its index. Adding the index to the CPU model reduces its text score by 1.7%.
- Code shows the widest gap. The RTX model uses 37.6% fewer bits than the CPU model with its index and scores lower on all 19 coding tasks. The index reduces the CPU model's code score by 0.9%.
