# NyArness

Лёгкий нативный локальный LLM-движок и рабочее место на Rust: чат с ветками, «рентген»
GGUF-файла до загрузки модели, честная телеметрия памяти в стиле «план против факта»,
изолированные сайдкар-бэкенды и поддержка удалённых OpenAI-совместимых API. Без
браузерных движков, Electron и Tauri.

`llm-deck` в исходном чертеже — условное имя; проект называется **NyArness**.

## Статус

| Этап | Что | Состояние |
|---|---|---|
| M0 | Каркас workspace, `core-ipc`, `worker-host`, `worker-mock` | Готово |
| M1 | `hw-telemetry`: `sysinfo` + NVML + DXGI (Windows) / DRM sysfs (Linux) + Unified-эвристика | Готово (macOS/прочие — RAM/CPU/worker RSS без GPU) |
| M2 | `gguf-inspector`: заголовок v2/v3, тензоры, KV-оценка, CLI | Готово |
| M3 | `worker-llama` | Зарезервировано: каталог вне workspace, ждёт C++/GPU-тулчейн |
| M4 | `storage-sqlite`: ветки чатов, FTS5, пресеты, калибровки памяти | Готово (API хранилища; GUI пока использует demo-пресет) |
| M5 | `backend-openai` | Готово |
| M5 | `worker-prism` | Зарезервировано: каталог вне workspace |
| GUI | `app-gui` на eframe/egui: Win98-окно, чат с ветками, сайдбар «Чаты / Модели», панель памяти, стек слоёв, графики gen/prefill, калибровки | Прототип готов; мок-контент компилируется только под не-default feature `demo`, реальные крейты в GUI ещё не подключены |

## Архитектура

```text
NyArness (workspace)
├── crates/
│   ├── core-ipc/         типы JSON-lines протокола UI <-> воркер, трейт BackendDriver
│   ├── gguf-inspector/   парсер GGUF v2/v3 без чтения весов + CLI
│   ├── hw-telemetry/     RAM/CPU/worker RSS + NVML + DXGI/sysfs, HardwareSnapshot
│   ├── storage-sqlite/   SQLite (bundled, WAL, FTS5): чаты, ветки, пресеты, калибровки
│   ├── worker-host/      спавн сайдкаров, JSON-lines пайпы, кольцо stderr-логов, kill-on-close
│   ├── worker-mock/      фейковый воркер: полный протокол без GPU и моделей
│   ├── backend-openai/   синхронный клиент OpenAI-совместимых /chat/completions
│   ├── app-gui/          eframe/egui-клиент в стиле Windows 98 (бинарник `nyarness`; demo-пресет только под feature `demo`)
│   ├── worker-llama/     зарезервировано (исключено из workspace)
│   └── worker-prism/     зарезервировано (исключено из workspace)
├── docs/
│   └── protocol.md       формат провода, жизненный цикл, коды ошибок, особенности бэкендов
├── AGENTS.md             правила и инварианты для участников/агентов
└── Cargo.toml            workspace, exclude для C++/внешних воркеров, release-профиль
```

Поток данных:

- UI (или тест) держит драйвер, реализующий `BackendDriver`: `WorkerProcess` из
  `worker-host` для сайдкаров, `OpenAiDriver` для HTTP. Команды `UiCommand` уходят
  в `send`, события `WorkerEvent` приходят из `events()`.
- Сайдкар общается JSON Lines через `stdin`/`stdout`. **`stdout` принадлежит только
  протоколу**, весь нативный вывод идёт в `stderr` и попадает в кольцевой `LogBuffer`.
- `gguf-inspector` читает только заголовок/метаданные/таблицу тензоров и считает
  размеры слоёв и KV-кэша до загрузки.
- `hw-telemetry` опрашивается фоновым потоком и отдаёт снимки RAM/CPU/VRAM, включая
  RSS воркера и (где доступно) VRAM конкретного PID.
- `storage-sqlite` хранит диалоги с ветвлением через `parent_id`, полнотекстовый поиск
  FTS5, пресеты запуска по фингерпринту модели и фактические калибровки памяти.

Подробности формата провода и семантики событий — в [`docs/protocol.md`](docs/protocol.md).

## Быстрый старт

Нужен актуальный стабильный Rust (`edition = "2024"`, с поддержкой `let`-chains — Rust 1.88+;
текущая проверенная сборка — `rustc 1.100.1`) и Cargo. На Windows для bundled SQLite и
TLS-провайдера `ureq` требуется рабочая MSVC-сборка (`cc`/`cmake` из Build Tools);
на Linux — обычный набор для сборки C/C++.

```powershell
cargo build --workspace
cargo test --workspace
cargo run -p app-gui                    # чистая сборка: без мок-данных и заготовленных реплик
cargo run -p app-gui --features demo    # автономный demo-пресет для обзора интерфейса
```

### GUI в стиле Windows 98

Окно (`crates/app-gui`, бинарник `nyarness`) использует `eframe`/`egui` с отключёнными
системными декорациями: заголовок с градиентом, пиксельные кнопки `_` / `□` / `❐` / `×`,
перетаскивание за шапку, ресайз за все 8 сторон и углов и собственный 2-пиксельный
3D-борт. На Windows 11 при старте вызывается `DwmSetWindowAttribute` с
`DWMWCP_DONOTROUND`, чтобы DWM не скруглял углы. Размер по умолчанию — 1360×860.

Раскладка:

- **Слева** — сайдбар с вкладками «Чаты» и «Модели (.gguf)». Во вкладке чатов есть поле
  поиска, кнопка «+ Новый чат» и полноширинные элементы с названием, временем и числом
  сообщений; выбранный чат подсвечен navy. Вкладка моделей показывает имя GGUF, число
  слоёв, вес, KV-головы и признак MoE.
- **Центр** — заголовок чата с тегом `minijinja: chat_template`, выпадающим «Сэмплинг» и
  счётчиком `KV: N / n_ctx`; карточки сообщений с цветной полосой (navy у USER, зелёная у
  ASSISTANT), статистикой `t/s · prefill t/s · tok`, ветками `< 1/2 >` и кнопкой
  «Регенерировать», inline-`code` и **bold**; поле ввода с отправкой по Enter и переносом
  по Shift+Enter.
- **Справа** — панель «ПАМЯТЬ» с режимами «План / Факт / Сверка», сегментными барами
  VRAM/RAM и легендой, блоком «Размещение и контекст» (слайдеры `n_gpu_layers`, `n_ctx`,
  кнопки `F16` / `Q8_0` / `Q4_0`), стеком слоёв `Embed · blk.0..N · Output` (зелёный —
  веса на GPU, синий — на CPU, янтарный — KV; ЛКМ двигает границу `n_gpu_layers`, ПКМ по
  MoE-слою отправляет его экспертов на CPU через `-ot`), группой «ТЕЛЕМЕТРИЯ» с
  графиками `gen t/s` и `prefill t/s`, метриками GPU/CPU и таблицей
  `MEMORY_CALIBRATIONS`.
- **Снизу** — статусбар; консоль JSON-lines IPC скрыта по умолчанию и включается кнопкой
  «Лог» или через меню «Вид».

**Мок-контент изолирован.** Заготовленные чаты, модели, ответы, логи и scripted-телеметрия
для обзора UI лежат только в `crates/app-gui/src/demo.rs` и компилируются лишь при
`--features demo` (не входит в `default`). Обычная сборка `cargo run -p app-gui` не
содержит этих строк в бинарнике и стартует с пустым состоянием. При подключении реальных
`gguf-inspector`, `hw-telemetry`, `storage-sqlite` и `worker-host` demo-пресет заменяется
источниками данных (или остаётся явным dev-режимом).

### Рентген GGUF

```powershell
cargo run -p gguf-inspector -- "C:\models\qwen2.5-7b-instruct-q4_k_m.gguf"
cargo run -p gguf-inspector -- "C:\models\qwen2.5-7b-instruct-q4_k_m.gguf" `
    --n-ctx 8192 --kv-k q8_0 --kv-v q8_0
cargo run -p gguf-inspector -- "C:\models\model.gguf" --json
```

CLI показывает версию/архитектуру, размер файла и данных, параметры внимания, оценку
KV на слой и всего, разбивку весов и таблицу `blk.i` (отдельно `attn`, `ffn`, `moe_exps`,
`other`). Если архитектура нестандартная (SSM/Mamba/RWKV, MLA, смешанные
`head_count_kv`, sliding window), оценка KV явно помечается как приблизительная с
указанием причины. Незнакомые `ggml_type` не ломают парсер: размеры берутся из разницы
смещений соседних тензоров.

### Телеметрия

```powershell
cargo run -p hw-telemetry --example dump
```

Пример делает три снимка с интервалом 500 мс и печатает `HardwareSnapshot`. На Windows
используются DXGI (перечисление адаптеров), PDH (`\GPU Adapter Memory(*)\Dedicated Usage`
и `Shared Usage` по `AdapterLuid` для честной системной занятости, а не только процесса
GUI), `D3DKMTQueryAdapterInfo` для сопоставления DXGI ↔ NVML по PCI-адресу и NVML (NVIDIA:
температура, ватты, утилизация, память процесса, если драйвер её отдаёт). Если системный
счётчик недоступен, `vram_used` / `shared_used` честно возвращают `None`. Дубли
интегрированных адаптеров DXGI схлопываются, `is_unified` выставляется для APU/iGPU,
чтобы UI не складывал общий пул с RAM дважды.

### Мок-воркер вручную

```powershell
'{"type":"probe"}' | cargo run -q -p worker-mock
```

В `stdout` приходит `Capabilities` (JSON-строка), в `stderr` — строка о старте. Полный
сценарий `Probe → LoadModel → Generate → Cancel → Unload` и захват `stderr` проверяются
интеграционными тестами `worker-mock` через `worker-host`:

```powershell
cargo test -p worker-host -p worker-mock
```

Длительности мока настраиваются переменными `NYARNESS_MOCK_LOAD_MS`,
`NYARNESS_MOCK_PREFILL_MS`, `NYARNESS_MOCK_TOKEN_MS`.

### OpenAI-совместимый бэкенд

`backend-openai` — библиотечный драйвер (без отдельного бинарника):

```rust
use backend_openai::{OpenAiConfig, OpenAiDriver};
use core_ipc::{BackendDriver, UiCommand};

let config = OpenAiConfig::new("http://localhost:1234/v1", "local-model")
    .with_api_key("sk-..."); // можно не задавать для локальных серверов
let mut driver = OpenAiDriver::new(config)?;
driver.send(UiCommand::Probe)?;
```

Он поддерживает SSE-стриминг и обычный JSON-ответ, учитывает `usage`, если сервер его
прислал, и честно сообщает об ошибках `http_<status>` / `request_failed` /
`invalid_stream`. Подробности — в `docs/protocol.md`.

## Хранилище

`storage_sqlite::Storage::open(path)` создаёт каталоги и базу (WAL, foreign keys,
`recursive_triggers` для корректного FTS5 при каскадных удалениях). Основные методы:

- диалоги: `create_conversation`, `list_conversations`, `rename_conversation`,
  `set_system_prompt`, `delete_conversation`;
- сообщения и ветки: `add_message`, `get_message`, `list_messages`,
  `children_of`, `message_path`, `delete_message`, `search_messages(query, limit)`;
- пресеты: `save_model_preset`, `get_model_preset`, `list_model_presets`,
  `delete_model_preset`;
- калибровки памяти: `insert_memory_calibration`, `latest_calibration(&CalibrationQuery)`,
  `recent_calibrations`.

## Тесты и качество

```powershell
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
# GUI нужно проверять в обоих режимах: чистый и с demo-пресетом
cargo clippy -p app-gui --all-targets --features demo -- -D warnings
cargo test -p app-gui --features demo
```

Тесты не требуют GPU, модели, интернета или открытия окна: GGUF-заголовки синтетические,
OpenAI-сервер поднимается на локальном `TcpListener`, воркер запускается как настоящий
дочерний процесс, GUI-тесты проверяют состояние, раскладку данных и inline-Markdown
headless. Smoke-тест телеметрии работает на реальной машине и не падает при отсутствии GPU.

## Документация

- [`docs/protocol.md`](docs/protocol.md) — протокол UI ↔ воркер, порядок событий, ошибки,
  особенности `worker-mock` и `backend-openai`.
- [`AGENTS.md`](AGENTS.md) — инварианты, команды, правила изменений и тестов.
- [`crates/worker-llama/README.md`](crates/worker-llama/README.md),
  [`crates/worker-prism/README.md`](crates/worker-prism/README.md) — планы и ограничения
  зарезервированных адаптеров.
- `crates/app-gui/src/demo.rs` — единственное место с заготовленным demo-контентом; файл
  компилируется только с feature `demo` и предназначен для замены реальными источниками.

## Что дальше

- Подключить реальные источники данных к панелям `app-gui`: `gguf-inspector` → список
  моделей, слои и прогноз памяти; `hw-telemetry` → RAM/VRAM, температуры, ватты и графики;
  `storage-sqlite` → чаты, ветки, FTS5, пресеты и калибровки; `worker-host` /
  `backend-openai` → загрузка, стриминг и отмена. После этого demo-пресет удаляется или
  остаётся явным dev-режимом.
- `worker-llama`: FFI/сайдкар поверх llama.cpp, разбор фактического размещения из логов,
  `-ot` для MoE-экспертов, отмена prefill/генерации; после него — реальная загрузка
  локальных GGUF из GUI.
- `worker-prism`: тонкий адаптер поверх CLI/рантайма prismllm.
- Уточнение KV-оценки для гибридных/MLA-моделей и самокалибровка compute-буфера по
  накопленным замерам.
