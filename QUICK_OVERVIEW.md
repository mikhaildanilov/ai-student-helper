# Помощник студента — краткий обзор

Telegram-бот отвечает на вопросы по официальным `.docx`-документам университета. Ищет по снимку корпуса (RAG), цитирует пункты, отвечает в личном чате и inline-карточкой.

## Схема потоков

```text
Студент ──► Telegram ◄──► Бот ──► FastAPI ──► PostgreSQL + pgvector
                            ▲                    ▲   │
                            │ claim/report       │   │ outbox_events
                            │                    │   ▼
                            └── Telegram      RAG worker ◄── RabbitMQ ◄── Outbox publisher
                              (edit message)    │  ▲
                                                │  └── PostgreSQL (запрос, корпус)
                                                ├──► Qwen ONNX (эмбеддинги, локально)
                                                └──► GigaChat-2 (ответ)

data/sources.yaml + data/documents/*.docx ──► Dagster ──► PostgreSQL (новый снимок корпуса)
                                                └──► artifacts/<sha256>.docx
```

## Кто что делает

- **Бот** — принимает вопросы, готовит заглушку/карточку, создаёт запрос в FastAPI, забирает готовые доставки и редактирует сообщения.
- **FastAPI** — идемпотентность, запросы, доставки, outbox, статусы, админ-GET для оператора.
- **Publisher** — шлёт `query_id` из outbox в RabbitMQ.
- **RAG worker** — ищет положения, вызывает Qwen и GigaChat-2, проверяет цитаты, сохраняет ответ.
- **Dagster** — собирает снимок корпуса: парсит `.docx`, режет на chunks, считает эмбеддинги, валидирует и публикует.
- **Streamlit** — панель оператора только на чтение.

## Где что хранится

| Где | Что |
|---|---|
| PostgreSQL: `dialogs`, `messages` | диалоги и реплики личного чата |
| PostgreSQL: `queries`, `query_attempts` | вопросы, статусы, попытки, зафиксированный снимок корпуса |
| PostgreSQL: `outbox_events` | очередь команд для RabbitMQ |
| PostgreSQL: `deliveries` | адреса Telegram и статусы доставки |
| PostgreSQL: `answers`, `answer_claims`, `answer_citations` | ответы, тезисы, цитаты |
| PostgreSQL: `retrieval_runs`, `retrieval_candidates` | диагностика поиска |
| PostgreSQL: `rag_configs`, `rag_state` | конфигурации RAG |
| PostgreSQL: `corpus_snapshots`, `corpus_documents`, `clauses`, `clause_chunks`, `clause_embeddings`, `corpus_state` | снимки корпуса, положения, chunks, векторы `vector(1024)` |
| RabbitMQ | только `query_id` в очереди `rag.queries` |
| `data/` | исходные `.docx` и `sources.yaml` (читает только Dagster) |
| `artifacts/` | копии оригиналов `<sha256>.docx` (пишет Dagster) |
| `models/` | ONNX-модель Qwen и токенизатор (только для worker и Dagster) |
| `prompts/` | версии промптов `v1` в образе worker |

## Путь вопроса

1. Бот вызывает `POST /v1/queries` → запрос `preparing`, фиксируется снимок корпуса.
2. Бот шлёт заглушку и вызывает `/ready` → создаются реплика, доставка и outbox → `accepted`.
3. Publisher → RabbitMQ → worker обрабатывает вопрос и сохраняет ответ → доставка `ready`.
4. Бот забирает доставку, редактирует сообщение, отчитывается. Ответ сохраняется до доставки, поэтому сбой Telegram не перезапускает RAG.
