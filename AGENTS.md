# AGENTS.md — NyArness

## Что за проект

NyArness — лёгкий нативный локальный LLM-движок и рабочее место на Rust: чат с ветками,
«рентген» GGUF до загрузки модели, честная телеметрия RAM/VRAM (план против факта),
сайдкар-бэкенды и удалённые OpenAI-совместимые API. Без браузерных движков, Electron,
Tauri и тяжёлого async-рантайма в UI. `llm-deck` в раннем чертеже — условное имя, проект
называется **NyArness**.

## Текущее состояние

- Готовы: `core-ipc`, `gguf-inspector`, `hw-telemetry`, `storage-sqlite`, `worker-host`,
  `worker-mock`, `backend-openai`, `docs/protocol.md`.
- `crates/app-gui` — прототип GUI на eframe/egui 0.38 (бинарник `nyarness`, кастомный
  Windows 98 chrome). Мок-контент (демо-чаты, модели, scripted-ответы/телеметрия) живёт
  только в `src/demo.rs` и компилируется не-default feature `demo`; обычная сборка стартует
  с пустым состоянием и не содержит этих строк. Реальные `gguf-inspector`, `hw-telemetry`,
  `storage-sqlite` и `worker-host` к панелям ещё не подключены.
- `crates/worker-llama` и `crates/worker-prism` — зарезервированные каталоги с README,
  исключены из `workspace.members`. Не добавлять их в дефолтную сборку, пока C++/
  CUDA/Vulkan/ROCm-тулчейн не станет воспроизводимым в CI.

## Карта репозитория

| Путь | Роль |
|---|---|
| `crates/core-ipc` | Единственный источник типов протокола (`UiCommand`, `WorkerEvent`, `LoadConfig`, …) и трейт `BackendDriver`. |
| `crates/gguf-inspector` | Парсер заголовка v2/v3 без чтения весов, группы тензоров, оценка KV, CLI. |
| `crates/hw-telemetry` | `sysinfo` + NVML + DXGI (Windows) / DRM sysfs (Linux), `HardwareSnapshot`. |
| `crates/storage-sqlite` | SQLite (bundled, WAL): ветвящиеся чаты, FTS5, пресеты, калибровки памяти. |
| `crates/worker-host` | Спавн сайдкаров, JSON-lines пайпы, `LogBuffer`, защита от зомби. |
| `crates/worker-mock` | Полный по протоколу фейковый воркер для UI без GPU/моделей. |
| `crates/backend-openai` | Синхронный HTTP-драйвер OpenAI-совместимых chat completions. |
| `crates/app-gui` | eframe/egui-клиент в стиле Windows 98: сайдбар «Чаты / Модели», ветвящийся чат, панель памяти, стек слоёв, графики gen/prefill, калибровки. Demo-пресет — только под feature `demo`. |
| `crates/worker-llama`, `crates/worker-prism` | Зарезервированные адаптеры вне workspace. |
| `docs/protocol.md` | Формат провода, порядок событий, коды ошибок, особенности бэкендов. |

## Команды

```powershell
cargo build --workspace
cargo test --workspace
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo run -p gguf-inspector -- path\to\model.gguf --n-ctx 8192 --kv-k q8_0 --kv-v q8_0
cargo run -p gguf-inspector -- path\to\model.gguf --json
cargo run -p hw-telemetry --example dump
'{"type":"probe"}' | cargo run -q -p worker-mock
cargo run -p app-gui                    # чистая сборка без мок-контента
cargo run -p app-gui --features demo    # автономный demo-пресет (мок-данные)
```

Первая сборка `storage-sqlite`/`backend-openai`/`app-gui` компилирует bundled SQLite,
TLS-провайдер `ureq` и egui/glow, поэтому занимает заметно дольше последующих. Clippy
обязателен к чистому выводу для всех таргетов, включая тесты. GUI проверяется в обоих
режимах: `cargo test -p app-gui`, `cargo test -p app-gui --features demo` и
`cargo clippy -p app-gui --all-targets --features demo -- -D warnings`.

## Инварианты (не нарушать)

1. **`stdout` сайдкара — только JSON Lines протокола.** Любой `println!`, `printf` из
   C/C++, логгер CUDA/Vulkan/ggml должен уходить в `stderr` или `WorkerEvent::Log`.
   Нераспознанная строка в `stdout` — баг воркера; хост превращает её в
   `Error { code: "bad_worker_output" }`. Новые воркеры не должны печатать в `stdout`
   ничего, кроме `emit(WorkerEvent)`.
2. **Протокол меняется только синхронно:** `core-ipc` + `docs/protocol.md` + все драйверы
   в одном изменении. Не добавлять «свои» JSON-поля в обход `core-ipc`. После
   терминального события запроса (`Loaded`, `Unloaded`, `GenerationStats`, `Error`)
   события с тем же `req_id` не отправляются. `Cancel` закрывает активный `Generate`
   событием `GenerationStats { stop_reason: "cancelled" }`.
3. **Воркеры живут только через `worker-host`.** На Windows — Job Object с
   `KILL_ON_JOB_CLOSE` и `CREATE_NO_WINDOW`; на Linux — `PR_SET_PDEATHSIG` + проверка
   `getppid()`; при `Drop` — короткое ожидание `Shutdown`, затем kill. `send` не должен
   блокировать UI на inference-цикле. Каждый воркер держит свои DLL/so в своей папке
   рантайма.
4. **Телеметрия честная.** Не выдавать оценку за факт: `exact_from_backend: false`, если
   цифры не из логов/API бэкенда. `vram_worker_used: None` означает «не атрибутируется»
   (WDDM, AMD/Intel), а не ноль. `is_unified = true` (APU/Apple Silicon) нельзя складывать
   с RAM — UI рисует один общий пул. Все размеры в байтах, время в миллисекундах.
5. **GGUF-парсер не читает веса.** Только заголовок, метаданные и таблица тензоров;
   строки ограничены `MAX_STR_LEN`, большие массивы пропускаются, `n_dims`/счётчики
   ограничены. Размеры тензоров берутся из разницы смещений, поэтому незнакомый
   `ggml_type` не ломает инспектор. Нестандартные архитектуры (SSM/Mamba/RWKV, MLA,
   смешанные `head_count_kv`, sliding window) помечаются через `kv_estimate_caveat` —
   формула KV для них приблизительная.
6. **SQLite-схема — только через миграции `user_version`.** Не редактировать `SCHEMA_V1`
   после релиза «на месте» — добавлять следующую миграцию. На каждом соединении:
   `foreign_keys = ON`, `recursive_triggers = ON` (иначе FTS5-триггеры не срабатывают при
   `ON DELETE CASCADE`), WAL. Ветвление чата — через `parent_id` (редактирование и
   регенерация создают соседей с тем же родителем). Пресеты привязаны к
   `model_fingerprint`, а не к пути. Калибровки — фактические замеры, не догадки.
7. **Бэкенды изолированы.** `worker-llama`/`worker-prism` не тянут C++/CUDA/Vulkan/ROCm
   в `app-gui` и основные крейты. `backend-openai` отправляет только стандартные поля
   Chat Completions (`model`, `messages`, `stream`, `max_tokens`, `temperature`, `top_p`,
   опционально `seed`, `stop`); `top_k`/`min_p`/`repeat_penalty` не отправляются.
   `Capabilities` отражает реальные возможности (`supports_tensor_override: false`, если
   `-ot` не поддерживается).
8. **GUI — только нативное, экономное и без мок-контента в обычной сборке.** `app-gui`
   использует eframe/egui с renderer `glow` (default-features выключены, wgpu не
   подключается), без браузерных движков. Заготовленные чаты, ответы, модели, логи и
   scripted-телеметрия допустимы только в `crates/app-gui/src/demo.rs` под не-default
   feature `demo`; в обычной сборке никаких «случайно» захардкоженных реплик, демо-чатов
   и фейковой телеметрии в UI-пути. Demo-функции заменяются реальными источниками
   (`gguf-inspector`, `hw-telemetry`, `storage-sqlite`, `worker-host`), а не тащатся в
   прод-путь. Держать Win98 chrome (`window_chrome.rs`, `win98.rs`) и структуру из
   референса: сайдбар с вкладками «Чаты / Модели (.gguf)», карточки сообщений с ветками
   и статистикой, правая панель «ПАМЯТЬ» (План/Факт/Сверка), «Размещение и контекст»,
   стек слоёв `Embed · blk.0..N · Output` (GPU — зелёный, CPU — синий, KV — янтарный,
   ЛКМ двигает границу слоёв, ПКМ по MoE-слою переключает `-ot` экспертов на CPU),
   «ТЕЛЕМЕТРИЯ» с графиками `gen t/s` / `prefill t/s` и метриками GPU/CPU,
   `MEMORY_CALIBRATIONS`. Никаких бесконечных `request_repaint()`: перерисовка по
   событиям/анимациям/телеметрии (`request_repaint_after`). Опрос телеметрии — в фоновом
   потоке, не в UI-потоке; тяжёлые вычисления и блокирующий HTTP — не в UI-потоке. Смена
   бэкенда — через `BackendDriver`, без перезапуска UI и потери черновиков.
9. **Крейты и зависимости.** Новые зависимости — через `cargo add` под актуальный
   тулчейн и в самый узкий крейт; не тащить `tokio`, `reqwest`, GUI-фреймворки или
   C++-биндинги в общие крейты. `Cargo.lock` коммитится. Комментарии, имена и тексты
   ошибок в коде — на английском; README/AGENTS/`docs` — на русском.

## Тесты

- `gguf-inspector`: синтетические GGUF v2/v3 в памяти/временном файле, неизвестный
  `ggml_type`, выравнивание, массивы, ошибки (магия, версия, гигантская строка, обрезка).
  Не коммитить реальные веса в тесты.
- `storage-sqlite`: in-memory и файловая БД, ветки/`message_path`, FTS5 (префиксы,
  пунктуация, каскадные удаления + `integrity-check`), пресеты, калибровки.
- `worker-mock` + `worker-host`: интеграционные тесты через реальный бинарник
  (`Probe` → `LoadModel` → `Generate`, `Cancel`, `stop`, `Unload`, `stderr`-кольцо,
  битый JSON). Новое поведение протокола — сначала тест.
- `backend-openai`: локальный `TcpListener`-мок, SSE-поток, JSON-fallback, HTTP-ошибка,
  отмена в середине потока; без выхода в интернет.
- `hw-telemetry`: smoke-тест на реальной машине (RAM/CPU/текущий процесс); отсутствие
  GPU/драйвера не ошибка. Учитывать, что на Windows iGPU может отдаваться несколько раз
  с разными LUID — дубли интегрированных адаптеров схлопываются.
- `app-gui`: headless-тесты inline-Markdown, палитры, пустого состояния (default) и
  demo-логики под `--features demo` (оценка памяти, MoE `-ot`, send/regenerate/cancel,
  завершение decode, сброс телеметрии). **Живой запуск окна — только после явного вопроса
  пользователю:** он параллельно использует ПК; не запускать GUI для «проверки наживую»
  без его согласия. Компиляция, clippy и headless-тесты окно не открывают.

## Git

- Основная ветка — `main`. Коммиты в conventional style: `feat:`, `fix:`, `docs:`,
  `test:`, `chore:` (например, `feat: add GGUF inspector crate`).
- Не коммитить `target/`, локальные БД (`*.db*`, `*.sqlite*`), `*.gguf`, `.env*`.
- Перед коммитом: `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`,
  `cargo test --workspace`; для изменений в `app-gui` дополнительно
  `cargo clippy -p app-gui --all-targets --features demo -- -D warnings` и
  `cargo test -p app-gui --features demo`.
