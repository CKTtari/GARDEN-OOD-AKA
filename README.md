# GARDEN-OOD-AKA

**Paper:** Graph-Aware Out-of-Distribution Detection and Active Knowledge Acquisition for Agent Memory  
**Authors:** Tianyi Gao, Haotian Jiang, Yaxin Deng, and Hongchao Qin  
**Published in:** Proceedings of the Twentieth ACM International Conference on Web Search and Data Mining (WSDM '27), February 15–19, 2027, Hong Kong, China  
**Track:** WSDM 2027 Findings  
**DOI:** [10.1145/3862322.3863844](https://doi.org/10.1145/3862322.3863844)

GARDEN detects unsupported queries over typed agent-memory graphs and routes missing evidence to controlled acquisition.

## Repository structure

- `experiments/`: dataset adapters, feature export, detector, acquisition, runtime, and downstream evaluation drivers.
- `src/`: native C++ feature and runtime implementations.
- `data/`: downloaded benchmark files and generated preprocessing artifacts.
- `results/`: generated experiment outputs.

## Environment

Use Python 3.10 or newer, a C++17 compiler with OpenMP, and the dependencies in `requirements.txt`.

```sh
python -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`. On macOS or Linux, use `source .venv/bin/activate`.

The standard experiments use `sentence-transformers/all-MiniLM-L6-v2`. LoCoMo entity edges additionally use `dslim/bert-base-NER`. Cache the Hugging Face model weights locally before running, or pass a local model directory via `--model`.

## Data

Download and extract the following files into `data/raw/`:

| Workload | Source | Files |
| --- | --- | --- |
| LongMemEval | [Hugging Face](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned) | `longmemeval_cleaned_hf/longmemeval_s_cleaned.json` |
| LoCoMo | [GitHub](https://github.com/snap-research/locomo) and [MTEB](https://huggingface.co/datasets/mteb/LoCoMo) | `locomo_official/locomo10.json`; `locomo_hf/` retrieval files |
| 2WikiMultiHopQA | [GitHub](https://github.com/Alab-NII/2wikimultihop) | `2wikimultihop/dev.json` |
| HotpotQA | [Project page](https://hotpotqa.github.io/) | `hotpotqa/hotpot_dev_distractor_v1.json` |
| IIRC | [Allen AI](https://allenai.org/data/iirc) | `iirc/dev.json` |
| MuSiQue | [GitHub](https://github.com/StonyBrookNLP/musique) | `musique/musique_ans_v1.0_dev.jsonl` |
| MultiHop-RAG | [GitHub](https://github.com/yixuantt/MultiHop-RAG) | `multihoprag_github/MultiHopRAG.json`, `corpus.json` |
| FEVER | [Project page](https://fever.ai/) | `fever_hf/raw/train.jsonl`, `shared_task_dev.jsonl`, `wiki-pages.zip` |
| MultiFC | [Project page](https://www.copenlu.com/publication/2019_emnlp_augenstein/) | `MultiFC/original/multi_fc_publicdata/`; `MultiFC/codalab/reference_multi_fc.zip` |

For FEVER, build the title index and candidate/page cache before the acquisition RQ:

```sh
python experiments/fever_external_acquisition_run.py --help
python experiments/fever_external_acquisition_run.py --rebuild-title-index --rebuild-candidates
```

The original data licenses and citation files remain applicable. Generated files are written to `data/processed/` and `results/`, both ignored by Git.

## Detection pipeline

Run the experiment drivers from the repository root. First fit the shared query policy and schema adapters using training records:

```sh
python experiments/garden_protocol_validation_run.py --dataset all --seed 13 --train-policy-only
python experiments/garden_policy_adapter_run.py --datasets 2wikimultihopqa,fever,hotpotqa,iirc,locomo,longmemeval,multifc,multihoprag,musique --seed 13
```

Choose a dataset through the command-line option and export its native feature workload:

```sh
DATASET="${DATASET:?set DATASET to a supported workload name}"
python experiments/export_features.py --dataset "$DATASET" --split train_test --schema-adapter --reliability-features --threads 16
```

Run GARDEN and the standard detector baselines:

```sh
python experiments/garden_reliability_gated_detector_run.py --datasets "$DATASET" --eval-split test --feature-variant _shared-adapter_split-train_test --train-id-quantile 0.95 --output-tag rq1
python experiments/garden_kb_geometry_baselines_run.py --datasets "$DATASET" --eval-split test --feature-variant _shared-adapter_split-train_test
```

The `--datasets` and `--dataset` options accept the supported workload names shown by `--help`; no dataset is selected by hidden code in the release package.

## RQ1–RQ8

RQ1 uses `garden_reliability_gated_detector_run.py` and `garden_kb_geometry_baselines_run.py`.

RQ2 uses the reliability slice analysis on the validation split:

```sh
python experiments/export_features.py --dataset "$DATASET" --split train_validation --schema-adapter --reliability-features --threads 16
python experiments/garden_reliability_gated_detector_run.py --datasets "$DATASET" --eval-split validation --feature-variant _shared-adapter --train-id-quantile 0.95 --output-tag rq2
python experiments/garden_reliability_slice_analysis_run.py --scores "results/garden_reliability_gated_${DATASET}_rq2_scores.csv" --datasets "$DATASET"
```

RQ3 uses the component ablation rows emitted by `garden_reliability_gated_detector_run.py`.

RQ4 uses `garden_policy_validation_run.py` and `garden_policy_adapter_run.py` for shared policy and schema adaptation.

RQ5 uses the feature exporter’s `--edge-drop-rate` and `--edge-family-error-rate` options, followed by the detector command above. Parameter variants are passed through `--top-k`, `--radius`, and `--temperature`.

```sh
python experiments/export_features.py --dataset "$DATASET" --split train_test --schema-adapter --reliability-features --edge-drop-rate 0.10 --threads 16
python experiments/garden_reliability_gated_detector_run.py --datasets "$DATASET" --eval-split test --feature-variant _shared-adapter_split-train_test_noise-drop0.10-family0.00 --train-id-quantile 0.95
```

RQ6 uses the fixed-budget acquisition and insertion driver (after exporting `train_validation` features for `fever` and `multifc` as in RQ2):

```sh
python experiments/garden_reliability_gated_detector_run.py --datasets fever,multifc --eval-split validation --feature-variant _shared-adapter --output-tag rq6
python experiments/evaluate_acquisition.py --scores results/garden_reliability_gated_fever-multifc_rq6_scores.csv --operating results/garden_reliability_gated_fever-multifc_rq6_operating.csv --datasets fever,multifc --model all-MiniLM-L6-v2
```

RQ7 runs the native query-runtime and baseline-runtime drivers; both compile their C++ sources from `src/` when needed:

```sh
python experiments/garden_query_runtime_run.py --datasets longmemeval locomo multihoprag fever --threads 16 --run-id runtime
python experiments/garden_baseline_cpp_runtime_run.py --datasets longmemeval,locomo,multihoprag,fever --runtime-config results/cpp-runtime/garden_cpp_runtime_latency_config_runtime.json --split validation --threads 16
```

RQ8 uses the local Qwen3-8B checkpoint:

```sh
MODEL_PATH=/path/to/Qwen3-8B
python experiments/garden_llm_downstream_run.py --datasets "$DATASET" --split test --sample-size 100 --top-k 5 --max-new-tokens 100 --max-input-tokens 16384 --methods memory-rag,garden,flare,graphrag --flare-threshold 0.8 --model-path "$MODEL_PATH" --quantize-4bit --garden-scores "results/garden_reliability_gated_${DATASET}_rq1_scores.csv" --garden-thresholds "results/garden_reliability_gated_${DATASET}_rq1_operating.csv" --output-dir results/downstream --output-tag "$DATASET"
python experiments/llm_groundedness_eval.py --details "results/downstream/garden_llm_downstream_${DATASET}_details.csv" --model-path "$MODEL_PATH" --quantize-4bit --output-dir results/downstream/judge
```

All result paths are relative to the checkout root.

## Core implementation

The main Python implementation is in `experiments/`. The native C++ feature and runtime programs are in `src/`.

## Citation

```bibtex
@inproceedings{gao2027garden,
  title = {Graph-Aware Out-of-Distribution Detection and Active Knowledge Acquisition for Agent Memory},
  author = {Gao, Tianyi and Jiang, Haotian and Deng, Yaxin and Qin, Hongchao},
  booktitle = {Proceedings of the Twentieth ACM International Conference on Web Search and Data Mining},
  year = {2027},
  doi = {10.1145/3862322.3863844}
}
```

## License

MIT License; see [LICENSE](LICENSE). Third-party datasets and models retain their own licenses.
