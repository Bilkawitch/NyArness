# NyArness

Лёгкое нативное рабочее место для локальных LLM на Rust: интерфейс в стиле Windows 98 (`eframe`/`egui` + `glow`, без Electron/Tauri/WebView), ветвящийся чат, «рентген» GGUF до загрузки, честная телеметрия RAM/VRAM («план против факта»), супервизор локального `llama-server`, удалённые OpenAI-совместимые API и встроенный агентный контур с инструментами, скилами и MCP.

## Возможности

- **Локальные модели без отдельного сервера** — сайдкар `worker-llama` сам поднимает и контролирует локальный `llama-server` поверх loopback (изоляция DLL по папке рантайма, авто-включение `-fa on` для квантованного KV-кэша, скрытое окно, Windows Job Object с `KILL_ON_JOB_CLOSE`).
- **Рентген GGUF до загрузки** — `gguf-inspector` читает только заголовок, метаданные и таблицу тензоров без чтения весов: разбивка по слоям (`attn`, `ffn`, `moe_exps`, `other`), оценка KV-кэша (`F16` / `Q8_0` / `Q4_0`), вилка `min..max` для SWA-моделей и предупреждения для гибридных архитектур (SSM/Mamba/RWKV, MLA).
- **Честная телеметрия памяти** — `hw-telemetry` снимает системные показатели в фоновом потоке (`sysinfo` + NVML + DXGI/PDH на Windows, DRM sysfs на Linux): единая память iGPU/APU не складывается с RAM, недоступные счётчики честно показываются как `н/д`, калибровки пишутся только из точных цифр бэкенда.
- **Стек слоёв и MoE `-ot`** — в правой панели «ПАМЯТЬ» (`План` / `Факт` / `Сверка`) ЛКМ двигает границу `n_gpu_layers`, ПКМ по MoE-слою выносит его экспертов на CPU через `-ot`.
- **Чат с ветками и поиском** — `storage-sqlite` (bundled SQLite, WAL, FTS5): ветвление через `parent_id`, регенерация веток `< 1/2 >`, полнотекстовый поиск, пресеты моделей по фингерпринту, настраиваемые `max_tokens` и `reasoning_effort` со сворачиваемым блоком мыслей.
- **OpenAI-совместимые API** — встроенный синхронный драйвер `backend-openai` (SSE-стриминг, fallback на обычный JSON, сохранение ролей `system`/`user`/`assistant`, tool calling).
- **Агентный режим (`Агент...`)**:
  - встроенные инструменты: `list_files`, `read_file`, `grep_files` (ripgrep), `write_file`, `edit_file`, `load_skill`, `run_shell`, `run_python` (`python -I`);
  - настраиваемые политики `Выкл` / `Спрашивать` / `Авто` и инлайн-панель подтверждения (`Разрешить раз` / `Всегда в чате` / `Отклонить`), включая отдельный запрос при выходе за `workspace_root`;
  - скилы формата [`agentskills.io`](https://agentskills.io) (`SKILL.md` с YAML frontmatter и ленивой загрузкой тела);
  - подключение MCP-серверов (`stdio` и Streamable `http`, протокол `2025-11-25`) без `tokio`;
  - прикрепление файлов (`+ Файл`): небольшие UTF-8 файлы инлайнятся, крупные и бинарные передаются путём с подсказкой для инструментов;
  - в статический system prompt передаются ОС, `workspace_root` и активный shell (на Windows — PowerShell), а маркеры шага/времени добавляются только в хвост последнего сообщения, чтобы не сбрасывать KV-кэш;
  - автосжатие старых выводов инструментов при приближении к лимиту `n_ctx` и остановка при повторяющихся ошибках.

## Быстрый старт

### Требования

- Rust `1.88+` (`edition = "2024"`, проверено на `rustc 1.100.1`).
- Windows: MSVC Build Tools (для bundled SQLite и TLS-провайдера `ureq`). Linux: стандартный C/C++ тулчейн.
- Для локального запуска `.gguf`: готовый `llama-server` (`llama-server.exe` на Windows). `worker-llama` ищет его в:
  1. переменной окружения `NYARNESS_LLAMA_SERVER`;
  2. `<папка с nyarness.exe>/llama-runtime/` и `<папка с nyarness.exe>/`;
  3. `C:\AI\llama\cuda\` и `C:\AI\llama\cpu\` (Windows);
  4. `PATH`.

### Сборка и запуск

```powershell
# Сборка workspace (GUI, инспектор, телеметрия, agent-tools, worker-mock)
cargo build -p app-gui -p worker-mock

# Сборка сайдкара для локального llama-server (идёт вне workspace.members)
cargo build --manifest-path crates/worker-llama/Cargo.toml --target-dir target

# Запуск рабочей сборки
cargo run -p app-gui

# Автономный demo-пресет с мок-данными (для обзора интерфейса без моделей)
cargo run -p app-gui --features demo
```

> В обычной сборке `nyarness` нет мок-чатов и заготовленных ответов — весь demo-контент изолирован за feature `demo`.

## Утилиты CLI

```powershell
# Рентген GGUF (обычный вывод и JSON)
cargo run -p gguf-inspector -- "C:\models\model.gguf" --n-ctx 8192 --kv-k q8_0 --kv-v q8_0
cargo run -p gguf-inspector -- "C:\models\model.gguf" --json

# Дамп системной телеметрии (RAM / CPU / VRAM / NVML / PDH)
cargo run -p hw-telemetry --example dump
```

## Безопасность sandbox

- **Windows:** команды запускаются в `Job Object` (`KILL_ON_JOB_CLOSE`, лимит памяти и числа процессов, `DIE_ON_UNHANDLED_EXCEPTION`, базовые UI-ограничения), с `CREATE_NO_WINDOW`, очищенным окружением (без API-ключей/токенов) и `cwd = workspace_root`; Python запускается как `python -I`. При работе без прав администратора это **не** изоляция уровня VM или AppContainer — именно поэтому `write_file`, `edit_file`, `run_shell`, `run_python`, внешние MCP и выход за пределы `workspace_root` по умолчанию запрашивают подтверждение.
- **Linux:** дополнительно применяются Landlock LSM (read-only системные библиотеки, запись только в `workspace_root` и scratch-папку, опциональная блокировка сети), `PR_SET_PDEATHSIG` и `setrlimit`.

## Структура репозитория

```text
NyArness/
├── crates/
│   ├── core-ipc/         типы JSON-lines протокола UI <-> воркер, трейт BackendDriver
│   ├── gguf-inspector/   парсер GGUF v2/v3 без чтения весов + CLI
│   ├── hw-telemetry/     sysinfo + NVML + DXGI/PDH (Windows) / DRM sysfs (Linux)
│   ├── storage-sqlite/   SQLite (bundled, WAL, FTS5): чаты, ветки, пресеты, калибровки, агент
│   ├── agent-tools/      FS/ripgrep, SKILL.md, sandbox shell/python, синхронный MCP-клиент
│   ├── worker-host/      запуск сайдкаров, ограниченные JSON-lines пайпы, LogBuffer
│   ├── worker-mock/      протокольный мок-воркер для разработки и тестов без GPU
│   ├── backend-openai/   синхронный клиент OpenAI-совместимых /chat/completions
│   ├── app-gui/          eframe/egui-клиент в стиле Windows 98 (бинарник nyarness)
│   ├── worker-llama/     сайдкар-супервизор llama-server (вне workspace.members)
│   └── worker-prism/     зарезервированный адаптер (вне workspace.members)
├── docs/protocol.md      спецификация протокола UI <-> воркер
└── AGENTS.md             правила разработки, инварианты и команды проверки
```

## Документация для разработчиков

- [`docs/protocol.md`](docs/protocol.md) — формат провода, порядок событий, коды ошибок и особенности бэкендов.
- [`AGENTS.md`](AGENTS.md) — архитектурные инварианты, соглашения, команды `fmt` / `clippy` / `test` и правила тестирования.
- [`crates/worker-llama/README.md`](crates/worker-llama/README.md) и [`crates/worker-prism/README.md`](crates/worker-prism/README.md) — детали адаптеров.
