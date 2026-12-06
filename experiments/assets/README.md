# External data and pretrained weights

No data, predictions, or weights are distributed here. The MIT license
covers this repository's code only. `sources.py` records the immutable Hub
revisions, source files, and model license identifiers.

    python experiments/assets/fetch.py vision dtd DATA
    python experiments/assets/fetch.py language arc_challenge DATA
    python experiments/assets/fetch.py model Qwen/Qwen3-4B MODELS

Use the [training dependencies](../pools/requirements.txt). The vision
entry point fetches the exact DatasetDict to `DATA/<task>`. Language sources
are compiled into `DATA/<task>/{train,val,test}.jsonl`. To use existing local
files, add `--local SOURCE_DIR` to the language command and name the source
files by role and extension as specified in `sources.py` (e.g. `train.parquet`).
For the vision mechanism runs, append `--split-receipt SPLITS/dtd.json`
to write the fixed-pool split metadata alongside the downloaded input.
The model command prints the pinned snapshot directory. For vision models,
pass the designated safetensors file in that directory to the runners.
Upstream model terms apply: Apache-2.0 (SigLIP2, PE Core, Qwen, SmolLM3),
MIT (Phi-4-mini), the DINOv3 license, the NVIDIA Open Model License for
C-RADIO, and Apple's noncommercial research terms for AIMv2. Check the
pinned model cards and bundled license files for each model's conditions.

| Vision task | Original source and terms |
|---|---|
| DTD | [Oxford VGG](https://www.robots.ox.ac.uk/~vgg/data/dtd/), research use; the images retain their underlying terms. |
| DermaMNIST | [MedMNIST](https://medmnist.com/), CC BY 4.0; derived from the [HAM10000 data](https://doi.org/10.7910/DVN/DBW86T). |
| EuroSAT | [EuroSAT authors](https://github.com/phelber/EuroSAT), consult the dataset notice; Sentinel-2 source attribution applies. |
| GTSRB | [Benchmark terms and citation](https://benchmark.ini.rub.de/gtsrb_dataset.html); the data mirror does not declare a separate license. |
| Oxford-IIIT Pet | [Oxford VGG](https://www.robots.ox.ac.uk/~vgg/data/pets/), pinned card CC BY-SA 4.0. |
| CIFAR-100 | [Toronto CIFAR release](https://www.cs.toronto.edu/~kriz/cifar.html), no separate license specified on the pinned data card. |
| STL-10 | [Stanford release](https://cs.stanford.edu/~acoates/stl10/), no separate license specified on the pinned data card. |
| Stanford Cars | [Stanford project](https://ai.stanford.edu/~jkrause/cars/car_dataset.html), no separate license specified on the pinned data card. |
| SUN397 | [SUN database](https://vision.princeton.edu/projects/2010/SUN/), no separate license specified on the pinned data card. |
| RESISC45 | [Authors' benchmark](https://www.tensorflow.org/datasets/catalog/resisc45) (citation and source link); the pinned card lists its license as unknown. |

The language data terms and source repositories are listed in `sources.py`:
ARC (CC BY-SA 4.0), BoolQ (CC BY-SA 3.0), SciQ (CC BY-NC 3.0), and Financial
PhraseBank (CC BY-NC-SA 3.0). For MedQA and OpenBookQA, the original repository
licenses are MIT and Apache-2.0 respectively; the pinned data cards do not
specify separate question licenses. Check the original source before reuse.
