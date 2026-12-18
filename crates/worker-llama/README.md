# worker-llama (reserved)

Адаптер-сайдкар поверх `llama.cpp` для NyArness. Каталог намеренно исключён из
`workspace.members` в корневом `Cargo.toml`: UI, парсер GGUF, телеметрия, хранилище и
тесты должны собираться без C++/CUDA/Vulkan/ROCm тулчейна.

## Что здесь появится

- Бинарник, который говорит на JSON Lines из `core-ipc` (`docs/protocol.md`) и использует
  `worker-host` для спавна, пайпов и защиты от зомби-процессов.
- `llama_log_set(...)`: все логи `llama.cpp`/ggml/CUDA уходят в stderr или
  `WorkerEvent::Log`; `stdout` принадлежит только протоколу.
- Мягкий парсер фактического размещения из логов:
  `offloaded X/Y layers to GPU`, `load_tensors: ... buffer size = ... MiB`,
  `llama_kv_cache_init: ... KV buffer size = ... MiB`,
  `llama_new_context_with_model: ... compute buffer size = ... MiB`.
  Если формат лога не распознан — `exact_from_backend: false`, а UI показывает дельту
  телеметрии.
- Трансляция `LoadConfig::tensor_overrides` в `-ot` / `tensor_buft_overrides` для выноса
  MoE-экспертов (`blk.i.ffn_*_exps`) на CPU.
- Отмена через `AtomicBool`, проверяемый в prefill/generate-цикле; `Cancel` завершает
  запрос `GenerationStats { stop_reason: "cancelled" }`.
- Отдельная папка рантайма рядом с бинарником воркера (DLL/so CUDA/Vulkan/ROCm не должны
  смешиваться с другими бэкендами).

## Правила при реализации

1. Не добавлять крейт в дефолтные `members`, пока сборка не станет воспроизводимой в CI без
   GPU-тулчейна (или не появится отдельный feature/скрипт сборки).
2. Не менять формат провода в одностороннем порядке: сначала `core-ipc` + `docs/protocol.md`,
   затем воркер.
3. Любой неожиданный вывод в `stdout` — это баг: хост превратит такую строку в
   `WorkerEvent::Error { code: "bad_worker_output" }`.
4. Проверять на реальной модели: `Plan vs Fact`, `load_ms`, `eval_ms`, `stop_reason`,
   отсутствие зомби после закрытия UI.
