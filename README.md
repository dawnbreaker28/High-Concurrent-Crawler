# High Concurrent Crawler

A Python prototype for discovering and ranking web pages. A pool of workers fetches pages for each breadth-first layer, and HITS assigns hub and authority scores to the resulting link graph. The repository also includes an experimental Kafka pipeline for news classification and downstream processing.

## Try the crawler locally

Use Python 3.11 with the pinned Kafka client. The crawler modules open a Kafka connection on
import, so start a broker on `localhost:9092`. The command below starts one with Docker.

```bash
docker run --rm -d --name crawler-kafka -p 127.0.0.1:9092:9092 apache/kafka:3.9.1
```

Wait for Kafka to start, then install the dependencies and serve a two-page test site from the
repository root.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

site_dir="$(mktemp -d)"
printf '<a href="/article.html">Article</a>\n' > "$site_dir/index.html"
printf '<p>Sample article</p>\n' > "$site_dir/article.html"
python -m http.server 8765 --bind 127.0.0.1 --directory "$site_dir"
```

In a second terminal at the repository root, crawl two layers and print the URLs in descending authority order.

```bash
source .venv/bin/activate
python - <<'PY'
from producer_api.bfs import breadth_first_search
from producer_api.hits import filter_authorities

urls, graph = breadth_first_search(["http://127.0.0.1:8765/"], depth=2)
print(*filter_authorities(urls, graph), sep="\n")
PY
```

The article URL appears first, followed by the seed URL. Stop the test server with Ctrl+C
and remove the demo broker with `docker stop crawler-kafka`.

## News pipeline

The pipeline entry point is `python main.py` from the repository root. It reads `SOURCE_FILE` as one URL per line, crawls to `SEARCH_DEPTH`, and sends fetched HTML to the `producer.news` Kafka topic. The default `test.tsv` is a local input to create before running it. [Configuration](config.py)

The downstream stages need Kafka, Elasticsearch, and Redis on their configured local endpoints, plus `elasticsearch`, `redis`, `nltk`, `scikit-learn`, `torch`, `transformers`, and a trained BERT model at `MODEL_DIR`. The crawler example uses the Kafka broker alone.

| Path | Role |
| --- | --- |
| [`producer_api/`](producer_api/) | HTTP fetching, link extraction, BFS, and HITS ranking |
| [`classifier/`](classifier/) | Model training code and the BBC news dataset snapshot |
| [`categorize_service/`](categorize_service/) and [`collector_service/`](collector_service/) | Categorization, keyword extraction, and storage |
| [`publisher_api/`](publisher_api/) | Clustering and publishing experiments |

## License

[MIT](LICENSE)
