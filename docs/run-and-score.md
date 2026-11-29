# Run and score the line's model

These are the commands behind the figures in `docs/research/experiments`. Run them on a machine rented for the work, never on the machine you work from.

## Learn a run

Give the run its processors with `taskset` and plan its length in hours:

```sh
taskset -c 0,1 .venv/bin/python -u learn.py --out runs/NAME --model hybrid-pairs --width 384 --layers 8 \
	--data data-v2x16k --rate 0.25 --decay-over HOURS --until HOURS --eval-at HOURS --points-only \
	--mix MIXTURE
```

- `--decay-over HOURS --until HOURS` makes the learning rates fall to zero at the planned end.
- `--eval-at` lists the hours at which the run keeps a point in `runs/NAME/points/`. A longer run can keep several, for example `--eval-at 64 128`.
- `--data data-v2x16k` reads the data made with the v2x16k tokenizer. `--data data` reads v1's.
- An experiment gives each run two processors unless it says otherwise.
- A run alone on four or more processors reads more with `--workers 4`, for 3 GB more memory ([update-speed](research/experiments/update-speed.md)).

MIXTURE is the line's mixture, these 24 entries in this order:

```text
fineweb-edu:1 wikipedia:1 finemath-4plus:1 common-pile:1 fineweb-edu:1 pes2o:1 infiwebmath-4plus:1 common-pile:1
fineweb-edu:1 stackexchange:1 finemath-4plus:1 common-pile:1 fineweb-edu:1 project-gutenberg:1 infiwebmath-4plus:1
common-pile:1 fineweb-edu:1 news:1 finemath-4plus:1 common-pile:1 fineweb-edu:1 cccc:1 infiwebmath-4plus:1 common-pile:1
```

## Record a point

Record what the model predicts on the selection, then on the reserve:

```sh
.venv/bin/python -u mixing.py record runs/NAME/points/POINT --data data-v2x16k
.venv/bin/python -u mixing.py record runs/NAME/points/POINT --data data-v2x16k --reserve
```

Each command writes one recording into the point's directory.

## Score runs against each other

Score two recordings of the same positions. The first is the base:

```sh
.venv/bin/python -u mixing.py models base=BASE.pt other=OTHER.pt --data data-v2x16k --plain \
	--beside INDEX.pt --predictors 'corpus index 1 0.75' --priors 0.05 0.1 0.2
```

- Without options, `models` scores each run with its continuous caches.
- `--plain` scores each run alone as well.
- `--beside INDEX.pt` scores each run again with a corpus index's saved predictions of the same positions. With `--plain`, this gives the form that writes.
- Add `--reserve` and the reserve's recordings and predictions to score the reserve.
