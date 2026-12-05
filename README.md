# LLM Workload Analysis: Prompt Clustering and Serving Cost Simulation

Characterizing how people use a production LLM service and what it costs to serve them: multilingual prompt clustering, inference-log analytics and a latency/cost simulator for the Swiss [Apertus](https://arxiv.org/abs/2509.14233) models served by [Public AI](https://publicai.co).

![UMAP projections of prompt clusters under three language settings](docs/figures/umap_clustering_settings.png)
*Prompt clusters in UMAP space when clustering all languages jointly, each language separately, and English only.*

📄 [Report (PDF)](docs/report.pdf) · 🖼️ [Poster](docs/poster.pdf) · 📊 [Interactive results page](https://marc0-pol0.github.io/llm-workload-analysis/)

## Context

- **Course**: 263-3300-10L Data Science Lab, ETH Zurich, Fall 2025, an industry project with Public AI, a nonprofit inference service that runs Apertus models on infrastructure hosted in Switzerland.
- **Team**: Lukas Krajcik and Marco Paina (equal contribution), supervised by Joseph Low and Joshua Tan (Public AI) and Imanol Schlag (ETH AI Center). The original team repository is [lukaskr777/DSLAB_P9](https://github.com/lukaskr777/DSLAB_P9).
- **My part**: the prompt clustering pipeline (`clustering/`), the Public AI log analytics (`log_analysis/`), the shared utilities and data preparation scripts, and the generated HTML results page. Lukas built the workload and latency/cost simulator (`simulation/`). We designed the methodology and wrote the report together.
- **Code**: written from scratch by the team, with no course starter code.
- **Data**: prompt logs were provided by Public AI under a research data-use agreement and are not included. This repository only contains aggregate results. The clustering experiments use the public [`swiss-ai/apertus-sft-mixture`](https://huggingface.co/datasets/swiss-ai/apertus-sft-mixture) dataset.

## What it does

The project helps an inference provider plan a model launch: who the users are, what they ask for, and which compute cluster meets a latency target at the lowest cost.

1. **Prompt clustering**: embeds 200k prompts from the Apertus fine-tuning mixture (matching the scale of the production logs) and groups them into usage types, comparing mixed-language, per-language and English-only settings.
2. **Inference-log analytics**: profiles one month of Apertus-70B traffic (volume, weekly patterns, latency, tokens, success rates) and segments users by behavior.
3. **Latency and cost simulation**: generates synthetic user workloads calibrated on the logs, replays real or simulated requests through a batch scheduler over several GPU cluster configurations, and reports time-to-first-token and breakeven price per 1k tokens.
4. **Results page**: a static HTML report with all figures, metrics, word clouds and representative prompts.

## Technical highlights

- **Embedding model selection**: four sentence-transformers were compared (all-MiniLM-L6-v2, gtr-t5-base, stsb-xlm-r-multilingual, paraphrase-multilingual-mpnet-base-v2). The multilingual MPNet model (768-d) was kept. Embedding runs over shards merged through memory-mapped arrays.
- **Three clustering families on one representation**: UMAP (cosine, 70 neighbors, 15 dimensions), then HDBSCAN (density-based, minimum cluster size scaled to the dataset), Leiden community detection on the UMAP k-NN graph, and K-Means with a k-sweep on a subsample. Each is scored with silhouette, Davies–Bouldin, Calinski–Harabasz and noise fraction.
- **Language-aware pipeline**: cached language detection, per-language HDBSCAN whose minimum cluster size adapts to each language's size, and fallbacks for small languages or noise-dominated results.
- **Scaling to the full dataset**: UMAP, scaler and K-Means models fitted on a 5% sample label the full embedding matrix in memory-mapped batches.
- **User segmentation**: per-user features (activity span, sessions, inter-request time, peak hour, token ratios, latency, success rate) are clustered with K-Means. k is chosen by silhouette, and solutions with very small clusters are rejected, so the outputs stay aggregate.
- **Workload model and scheduler** (Lukas): von Mises arrival times around the daily peak, lognormal prompt lengths with completion lengths conditioned on prompt length, and a vLLM-inspired batch scheduler with batch-size-dependent throughput efficiency. A FastAPI page runs scenarios interactively.

## Getting started

Requires Python 3.11.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**Prompt clustering** (public data). Run from the repository root. Embedding 200k prompts is much faster on a GPU.

```bash
mkdir -p data/swiss-ai_apertus-sft-mixture
python -c "from datasets import load_dataset; load_dataset('swiss-ai/apertus-sft-mixture', split='train').to_parquet('data/swiss-ai_apertus-sft-mixture/train.parquet')"

python scripts/create_sampled_data.py              # 5% sample -> small_train.parquet
python -m clustering.apertus_overview              # exploratory plots
python scripts/split_small_train.py                # 10 shards for embedding
python -m clustering.apertus_embeddings            # sentence embeddings per shard
python scripts/merge_split_files.py                # merge shards
python -m clustering.apertus_clustering            # UMAP + HDBSCAN / Leiden / K-Means
python -m clustering.apertus_clustering_plots
python -m clustering.apertus_langwise_clustering   # per-language and English-only runs
python -m clustering.apertus_langwise_clustering_plots
python scripts/build_html_report.py                # writes index.html
```

**Simulator**. The workload generator runs on synthetic data:

```bash
python -m simulation.usage_simulation
```

The notebooks in `simulation/notebooks/`, the web UI (`uvicorn simulation.html_page.main:app`) and the scripts in `log_analysis/` read the Public AI log export under `data/litellm/`, which is not public. `log_analysis/export_litellm_to_parquet.py` builds that export from the PostgreSQL database (credentials via `DB_HOST`, `DB_NAME`, `DB_USER`, `DB_PASSWORD`).

## Results

### Prompt clustering

| Setting | Clusters | Noise (%) | Silhouette ↑ | Davies–Bouldin ↓ |
|:--|--:|--:|--:|--:|
| Mixed languages | 38 | 33.7 | **0.488** | **0.680** |
| Per-language | 57 | 22.9 | 0.286 | 10.6 |
| English-only | 22 | 26.5 | 0.464 | 0.689 |

Clustering all languages jointly gives the most compact and best-separated clusters: multilingual embeddings place the same intent close together across languages, so language works better as an attribute than as the primary split. English-only clustering yields fewer, more specific clusters, such as math questions. Splitting by language fragments the space. Word clouds, top terms and representative prompts for every cluster are on the [results page](https://marc0-pol0.github.io/llm-workload-analysis/).

### Production traffic

<p>
  <img src="docs/figs/litellm_apertus70b_usage/heatmap_weekday_hour_requests.png" width="49%" alt="Requests by weekday and hour">
  <img src="docs/figs/litellm_apertus70b_performance/daily_latency_quantiles.png" width="49%" alt="Daily latency quantiles">
</p>

Traffic concentrates on weekday working hours. User-level K-Means (k = 3, silhouette 0.311) separates about 14.7k occasional users (a median of 2 requests), 5.2k returning users (a median of 10 requests over several active days) and a group of 265 users whose requests almost all failed.

### Latency and cost simulation

On real launch-day traffic, the simulator tracks the observed hourly time-to-first-token and decode latency. Median errors are −0.04 s (prefill) and −0.96 s (decode).

![Simulated vs observed latency](docs/figures/simulator_validation.png)

Under real and calibrated synthetic traffic, several cluster configurations meet the latency target and faster hardware drives most of the gains. In a 20k-user stress scenario, queueing dominates latency and only the larger clusters remain viable, where adding replicas pays off more than upgrading GPUs.

![Workload scenarios](docs/figures/workload_real_vs_simulated.png)

![Latency and breakeven price per cluster configuration](docs/figures/latency_cost_tradeoffs.png)

## Repository structure

```
clustering/        Prompt embedding, UMAP, HDBSCAN / Leiden / K-Means, language-wise clustering, plots
log_analysis/      Public AI (LiteLLM) usage, performance, behavior and user-clustering analyses; DB export
simulation/        Workload generator, batch scheduler, cluster configs, FastAPI UI, analysis notebooks
utils/             Shared I/O, plotting and data-cleaning helpers
scripts/           Dataset sampling/sharding/merging and HTML report builder
docs/              Report, poster, README figures and the static results page (GitHub Pages)
```

## License

MIT, see [LICENSE](LICENSE). Data analyzed in this project was provided by Public AI.
