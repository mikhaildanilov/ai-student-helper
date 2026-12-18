# Помощник студента по регламентам университета

Telegram-бот отвечает на вопросы об учебных процедурах по официальным `.docx`-документам университета. Поиск выполняется по снимку корпуса (RAG), ответ цитирует конкретные положения и доставляется редактированием сообщения в личном чате или в inline-карточке.

## Как устроен проект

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

- **Бот** принимает вопросы, готовит заглушку или inline-карточку, создаёт запрос в FastAPI, забирает готовые доставки и редактирует сообщения.
- **FastAPI** обеспечивает идемпотентность, запросы, доставки, outbox, статусы и административные `GET` для оператора.
- **Outbox publisher** публикует `query_id` из outbox в RabbitMQ.
- **RAG worker** ищет положения, вызывает локальную Qwen ONNX и GigaChat-2, проверяет цитаты и сохраняет ответ.
- **Dagster** собирает снимок корпуса: парсит `.docx`, режет положения на chunks, считает эмбеддинги и публикует снимок.
- **Streamlit** показывает оператору запросы, трассы, доставки и снимки корпуса только для чтения.

## Структура репозитория

```text
docs/                 архитектура, стек и другие документы проекта
.opencode/            правила и конфигурация ИИ-агентов
src/                  исходный код приложения
tests/                автотесты и фикстуры
data/                 манифест источников и исходные .docx для Dagster
prompts/              версионированные промпты RAG-конвейера
docker/               конфигурация Dagster, Prometheus, Grafana и сертификат
alembic/              миграции базы данных
Dockerfile            образ приложения
docker-compose.yml    запуск всего стека
```

## Запуск

Требуются Docker и Docker Compose. Для локальной разработки также нужен `uv`.

1. Создайте файл окружения:

   ```bash
   cp .env.example .env
   ```

   Заполните в `.env` пароли PostgreSQL и RabbitMQ, пароли администратора Grafana, токены `BOT_API_TOKEN` и `OPERATOR_API_TOKEN`, `TELEGRAM_BOT_TOKEN`, а также параметры GigaChat-2 (`GIGACHAT_CREDENTIALS` или `GIGACHAT_CLIENT_ID` и `GIGACHAT_CLIENT_SECRET`). Не коммитьте `.env` и секреты.

2. Разместите локальную ONNX-модель эмбеддингов и токенизатор в каталоге `models/qwen3-embedding-0.6b-int8-onnx/`:

   ```text
   models/qwen3-embedding-0.6b-int8-onnx/
     model.onnx
     tokenizer/
   ```

   Веса моделей не входят в репозиторий. При необходимости укажите SHA-256 файла в `EMBEDDING_MODEL_SHA256` и проверьте `EMBEDDING_MAX_INPUT_TOKENS`.

3. Добавьте документы `.docx` в `data/documents/` и опишите их в `data/sources.yaml`. Путь `source_path` указывается относительно `data/documents/`.

4. Соберите и запустите стек:

   ```bash
   docker compose up -d --build
   ```

   Одноразовый job `migrate` применит миграции и создаст роли БД. После старта выполните job сборки снимка корпуса в Dagster — он создаст активный снимок и посчитает эмбеддинги.

5. Операторские интерфейсы доступны только на localhost:

   - Dagster — http://127.0.0.1:3000
   - Streamlit — http://127.0.0.1:8501
   - Grafana — http://127.0.0.1:3001
   - RabbitMQ management — http://127.0.0.1:15672

Для локальной разработки:

```bash
uv sync --dev
uv run pytest
uv run ruff check .
```

Автотесты не обращаются к настоящим Telegram, GigaChat, RabbitMQ и ONNX-модели: внешние клиенты заменяются подменами.

## Документация

- [`docs/architecture.md`](docs/architecture.md) — нормативная спецификация: контракты, состояния, схема БД, RAG-конвейер, развёртывание и приёмочные проверки.
- [`docs/stack.md`](docs/stack.md) — стек технологий и ограничения по версиям.
