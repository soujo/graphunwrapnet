### GraphUnWrapNet

#### Repository layout

```text
graphunwrapnet/
├── pyproject.toml
├── requirements.txt
├── README.md
├── scripts/
│   └── train.py
├── src/
│   └── modulo_eeg/
│       ├── __init__.py
│       ├── cli.py
│       ├── config.py
│       ├── crf.py
│       ├── data.py
│       ├── graph.py
│       ├── io_utils.py
│       ├── metrics.py
│       ├── model.py
│       ├── pipeline.py
│       ├── schedule.py
│       └── training.py
└── tests/
    ├── test_crf.py
    ├── test_data_utils.py
    ├── test_graph.py
    ├── test_model.py
    └── test_training_smoke.py
```

#### Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

#### Run training

Default run:

```bash
python scripts/train.py
```

Override common options:

```bash
python scripts/train.py   --data-dir "/path/to/your/dataset/folder"   --run-root "/path/to/your/output/folder"   --epochs 100   --batch-size 64   --lambdas 0.6.0.5,0.4,0.3,0.25,0.2
```

You can also use the module entrypoint:

```bash
python -m modulo_eeg.cli --help
```

#### Testing

```bash
pytest -q
```


