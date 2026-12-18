# Протокол UI ↔ воркер (JSON Lines)

Единственный источник истины по типам — `crates/core-ipc`. Этот документ фиксирует
формат провода, порядок событий и договорённости, которые обязаны соблюдать все
бэкенды: `worker-mock`, `worker-llama` (позже), `worker-prism` (позже) и
`backend-openai`.

## 1. Транспорт

- **stdin воркера** — команды `UiCommand`, по одной JSON-объекту на строку.
- **stdout воркера** — события `WorkerEvent`, по одному JSON-объекту на строку.
- Кодировка UTF-8, перевод строки `\n`, без pretty-print. Пустые строки
  игнорируются.
- **`stdout` принадлежит только протоколу.** Любой вывод C/C++, логгера CUDA/Vulkan/ggml,
  `printf`, `eprintln`-подобных библиотек и т.п. идёт в `stderr` или в
  `WorkerEvent::Log`. Хост (`worker-host`) читает `stderr` в кольцевой буфер логов, а
  нераспознанную строку в `stdout` превращает в
  `WorkerEvent::Error { req_id: null, code: "bad_worker_output" }`.
- Закрытие `stdin` (EOF) или команда `Shutdown` завершают воркер. Отдельного
  подтверждения у `Shutdown` нет: признак завершения — закрытие канала событий и выход
  процесса.
- `backend-openai` не является процессом, но общается с UI через те же типы
  `UiCommand`/`WorkerEvent` и тот же трейт `BackendDriver`.

Примеры ниже отформатированы для читаемости; по проводу каждый объект занимает ровно
одну строку.

## 2. Общие соглашения

- Дискриминатор `type` — `snake_case`-имя варианта (`load_model`, `generation_stats`, …).
- `req_id` — положительное целое, которое назначает UI. Оно уникально среди активных
  запросов; все события одного запроса несут тот же `req_id`. `Probe`/`Capabilities` и
  `Log` обходятся без `req_id`. В `Error` поле `req_id` равно `null`, если ошибка не
  относится к конкретному запросу (битый JSON, обрыв пайпа, выход воркера).
- Единицы: размеры — байты; длительности — миллисекунды (`f64`, если нужна дробная
  часть); `progress` — от `0.0` до `1.0`; `temperature`, `top_p`, `min_p`,
  `repeat_penalty` — обычные float-параметры сэмплинга.
- `stop_reason` — `snake_case`-строка. Основные значения:
  - `"stop"` — сработал стоп-сигнал/конец ответа;
  - `"length"` — достигнут `max_tokens`;
  - `"cancelled"` — запрос отменён через `Cancel` или выгрузку/остановку;
  - `"eof"` — поток оборвался без явного признака завершения (например, SSE без
    `[DONE]` и без `finish_reason`).
  Бэкенд может вернуть собственное значение (например, `finish_reason` внешнего API);
  UI показывает неизвестные значения как есть.
- Запрос закрывается ровно одним терминальным событием:
  - `LoadModel` → `Loaded` или `Error` с тем же `req_id`;
  - `UnloadModel` → `Unloaded` или `Error` с тем же `req_id`;
  - `Generate` → `GenerationStats` или `Error` с тем же `req_id`.
- Пока запрос не закрыт, UI обязан принимать `Token` с его `req_id`. После
  терминального события события с этим `req_id` приходить не должны.
- Числовые float-параметры (`tensor_split`, `temperature`, `top_p`, `min_p`,
  `repeat_penalty`) должны быть конечными (`is_finite()`): `NaN`/`Inf` отклоняются на
  стороне драйвера (`UiCommand::validate`), иначе `serde_json` молча превращает их в `null`.
- Неизвестные поля в объектах следует игнорировать (текущий `serde`-десериализатор так и
  делает). Неизвестные значения `type` у `WorkerEvent` на текущей версии протокола
  считаются ошибкой `bad_worker_output` (типы и воркеры обновляются синхронно). Новые
  необязательные поля добавляются с дефолтом; переименование/удаление полей и смена единиц
  — ломающее изменение.

## 3. Команды (`UiCommand`)

| `type` | Поля | Назначение |
|---|---|---|
| `probe` | — | Запросить `Capabilities`. Можно повторять. |
| `load_model` | `req_id`, `cfg` | Загрузить модель/инициализировать контекст. |
| `unload_model` | `req_id` | Выгрузить модель, отменить активную генерацию. |
| `generate` | `req_id`, `prompt`, `messages` (опционально), `tools` (опционально), `sampling` | Запустить генерацию по готовому `prompt` (локальные воркеры) или структурированным `messages` + `tools` (`worker-llama`, `backend-openai`). |
| `cancel` | `req_id` | Отменить активный запрос `Generate` с этим `req_id`. |
| `shutdown` | — | Завершить воркер. |

`LoadConfig`:

| Поле | Тип | Смысл |
|---|---|---|
| `model_path` | string | Путь к GGUF для локального воркера. `backend-openai` игнорирует. |
| `n_ctx` | u32 | Размер контекста. |
| `n_batch`, `n_ubatch` | u32 | Размеры батчей prefill/decode. |
| `n_threads` | u32 | Потоки CPU. |
| `n_gpu_layers` | i32 | Число слоёв на GPU; воркер сам ограничивает разумным диапазоном. |
| `main_gpu` | u32 или null | Основная видеокарта. |
| `tensor_split` | float[] | Пропорции распределения по GPU. |
| `kv_type_k`, `kv_type_v` | string | Типы KV-кэша: `f16`, `q8_0`, `q4_0`, … |
| `flash_attn`, `mmap` | bool | Флаги llama.cpp. |
| `tensor_overrides` | `{pattern, device}[]` | Правила `-ot`: регулярка/префикс имени тензора → id устройства (`"CPU"`, `"CUDA0"`, …). |

`SamplingParams`:

| Поле | Тип | Смысл |
|---|---|---|
| `max_tokens` | u32 | Максимум новых токенов; `0` — не генерировать. |
| `temperature` | f32 | Температура. |
| `top_p` | f32 | Nucleus sampling. |
| `top_k` | i32 | Top-k. |
| `min_p` | f32 | Min-p. |
| `repeat_penalty` | f32 | Штраф за повторы. |
| `seed` | u64 или null | `null` — случайный seed на стороне бэкенда. |
| `stop` | string[] | Стоп-строки; пустой массив — нет стоп-строк. |
| `reasoning_effort` | string или отсутствует | Необязательный уровень размышления (`"none"`, `"low"`, `"medium"`, `"high"`). Пропускается на проводе при `None`. |

Примеры команд:

```json
{"type":"probe"}
```

```json
{
  "type": "load_model",
  "req_id": 1,
  "cfg": {
    "model_path": "C:/models/qwen2.5-7b-instruct-q4_k_m.gguf",
    "n_ctx": 8192,
    "n_batch": 2048,
    "n_ubatch": 512,
    "n_threads": 8,
    "n_gpu_layers": 24,
    "main_gpu": 0,
    "tensor_split": [1.0],
    "kv_type_k": "q8_0",
    "kv_type_v": "q8_0",
    "flash_attn": true,
    "mmap": true,
    "tensor_overrides": [
      {"pattern": "blk\\.[0-9]+\\.ffn_.*_exps", "device": "CPU"}
    ]
  }
}
```

```json
{"type":"generate","req_id":2,"prompt":"Объясни разницу между mmap и mlock в двух абзацах.","sampling":{"max_tokens":512,"temperature":0.8,"top_p":0.95,"top_k":40,"min_p":0.05,"repeat_penalty":1.1,"seed":null,"stop":["</s>"]}}
```

```json
{"type":"cancel","req_id":2}
```

```json
{"type":"unload_model","req_id":3}
```

```json
{"type":"shutdown"}
```

`prompt` — уже готовая строка для локальной модели. Если нужен шаблон чата из метаданных
GGUF, его рендерит вызывающая сторона (UI) до отправки `Generate`. Необязательное поле
`messages` (`[{ "role": "system" | "user" | "assistant", "content": "..." }]`,
пропускается на проводе при `None`) позволяет HTTP-бэкендам сохранять структуру ролей
вместо отправки плоской строки одним сообщением `user`.

## 4. События (`WorkerEvent`)

| `type` | Поля | Когда приходит |
|---|---|---|
| `capabilities` | `backend`, `version`, `devices`, `supports_tensor_override`, `supports_kv_quant`, `supports_tools` | Ответ на `Probe`. |
| `load_progress` | `req_id`, `progress`, `stage` | Во время `LoadModel`; прогресс не убывает. |
| `loaded` | `req_id`, `placement`, `load_ms` | Успешное завершение `LoadModel`. |
| `unloaded` | `req_id` | Завершение `UnloadModel`. |
| `token` | `req_id`, `text` | Очередной фрагмент ответа; конкатенация в порядке прихода даёт текст. |
| `reasoning_token` | `req_id`, `text` | Необязательный фрагмент размышления (`reasoning_content`) отдельно от основного ответа. |
| `tool_calls` | `req_id`, `calls` | Завершённые вызовы инструментов (`[{id, name, arguments}]`), отправляются до `generation_stats` с `stop_reason: "tool_calls"`. |
| `generation_stats` | `req_id`, `prompt_tokens`, `prompt_ms`, `eval_tokens`, `eval_ms`, `kv_used_tokens`, `stop_reason` | Терминальное событие успешной/отменённой генерации. |
| `log` | `level`, `text` | Необязательное диагностическое сообщение от бэкенда. |
| `error` | `req_id` (число или null), `code`, `message` | Ошибка запроса или общая ошибка канала/воркера. |

`DeviceSpec`: `{id, name, vram_total, is_unified}`. `vram_total` — выделенная VRAM
(для CPU — `0`), `is_unified` — общий пул с RAM (APU/Apple Silicon), такую память нельзя
складывать с `ram_*`.

`ActualPlacement`:

| Поле | Тип | Смысл |
|---|---|---|
| `offloaded_layers`, `total_layers` | u32 | Сколько слоёв реально ушло на GPU из общего числа. |
| `devices` | `DeviceMemoryBreakdown[]` | Разбивка по устройствам: `device_id`, `model_bytes`, `kv_bytes`, `compute_bytes`, `other_bytes`. |
| `exact_from_backend` | bool | `true` только если цифры взяты из факта бэкенда (логи/API). `false` — оценка, мок или запасной вариант через дельту телеметрии. UI обязан показывать источник. |

Примеры событий:

```json
{
  "type": "capabilities",
  "backend": "mock",
  "version": "0.1.0",
  "devices": [
    {"id": "CUDA0", "name": "Mock GPU 0 (8 GiB)", "vram_total": 8589934592, "is_unified": false},
    {"id": "CPU", "name": "Mock CPU", "vram_total": 0, "is_unified": false}
  ],
  "supports_tensor_override": true,
  "supports_kv_quant": true
}
```

```json
{"type":"load_progress","req_id":1,"progress":0.4,"stage":"allocating tensors"}
```

```json
{
  "type": "loaded",
  "req_id": 1,
  "placement": {
    "offloaded_layers": 16,
    "total_layers": 32,
    "devices": [
      {"device_id": "CUDA0", "model_bytes": 2147483648, "kv_bytes": 268435456, "compute_bytes": 268435456, "other_bytes": 0},
      {"device_id": "CPU", "model_bytes": 2147483648, "kv_bytes": 268435456, "compute_bytes": 0, "other_bytes": 0}
    ],
    "exact_from_backend": false
  },
  "load_ms": 362
}
```

```json
{"type":"unloaded","req_id":3}
```

```json
{"type":"token","req_id":2,"text":" Привет"}
```

```json
{
  "type": "generation_stats",
  "req_id": 2,
  "prompt_tokens": 42,
  "prompt_ms": 310.5,
  "eval_tokens": 128,
  "eval_ms": 8420.0,
  "kv_used_tokens": 170,
  "stop_reason": "stop"
}
```

```json
{"type":"log","level":"info","text":"worker-mock 0.1.0 ready"}
```

```json
{"type":"error","req_id":null,"code":"bad_json","message":"expected value at line 1 column 1"}
```

```json
{"type":"error","req_id":12,"code":"not_loaded","message":"no model is loaded; send load_model first"}
```

Смысл метрик `GenerationStats`:

- `prompt_tokens` — токены промпта; `prompt_ms` — время prefill (у потоковых HTTP-бэкендов
  без отдельного prefill-этапа это время до первого токена, TTFT).
- `eval_tokens` — сгенерированные токены; `eval_ms` — время генерации после prefill/до
  первого токена. Для не-потокового JSON-ответа `eval_ms = 0.0`, а `prompt_ms` — полное
  время ответа. `eval_tps` по проводу не передаётся: UI считает
  `eval_tokens / (eval_ms / 1000)` только при `eval_ms > 0.0` (иначе `None`/«—»).
- `kv_used_tokens` — сколько токенов занимает контекст в KV-кэше (для удалённых бэкендов
  всегда `0`: кэш непрозрачен).
- Если бэкенд не смог получить точные числа (например, сервер не прислал `usage`),
  он обязан не выдумывать их: см. раздел про конкретный бэкенд.

## 5. Жизненный цикл и порядок событий

**Handshake**

1. UI → `probe`.
2. Воркер → `capabilities`.

`Capabilities.devices` и флаги фиксируют, что бэкенд реально умеет; UI не должен
показывать `-ot`-редактор или выбор кванта KV, если соответствующий флаг `false`.

**Загрузка**

1. UI → `load_model { req_id: 1, cfg }`.
2. Воркер → `load_progress { req_id: 1, progress, stage }` ноль или более раз
   (`progress` не убывает, заканчивается `1.0` у успешной загрузки).
3. Воркер → `loaded { req_id: 1, placement, load_ms }` **или**
   `error { req_id: 1, code, message }`.

`Cancel` во время `LoadModel` текущими воркерами не поддерживается: загрузка доводится до
конца и закрывается `loaded`/`error`. UI может не предлагать отмену загрузки.

**Генерация**

1. UI → `generate { req_id: 2, prompt, sampling }`.
2. Воркер → `token { req_id: 2, text }` ноль или более раз.
3. Воркер → `generation_stats { req_id: 2, …, stop_reason }` **или**
   `error { req_id: 2, code, message }`.

**Отмена**

1. UI → `cancel { req_id: 2 }`.
2. Воркер прекращает генерацию и закрывает запрос
   `generation_stats { req_id: 2, …, stop_reason: "cancelled" }`.
3. Токены, уже находившиеся «в полёте» до обработки отмены, могут прийти до
   `generation_stats`; после него событий с `req_id: 2` быть не должно. `Cancel` для
   неизвестного или уже закрытого `req_id` — no-op без ответа.

**Выгрузка**

1. UI → `unload_model { req_id: 3 }`.
2. Воркер отменяет активную генерацию (если она была) и выгружает модель.
3. Воркер → `unloaded { req_id: 3 }`.
   Незакрытая генерация при этом получает
   `generation_stats { req_id: 2, stop_reason: "cancelled" }`; это событие может прийти
   как до, так и после `unloaded`. После `unloaded` новый `generate` без нового
   `load_model` должен вернуть `error { code: "not_loaded" }`.

**Остановка**

UI → `shutdown` (или закрывает `stdin`). Воркер отменяет активную работу, завершает
процесс; хост закрывает канал событий. Отдельного события-подтверждения нет.

## 6. Коды ошибок

`code` — стабильная строка в `snake_case`; `message` — человекочитаемое пояснение для
лога/тултипа, его формулировка может меняться. UI обязан корректно обрабатывать
неизвестные коды (показать `code` + `message`, не паниковать).

| Код | Кто шлёт | Смысл |
|---|---|---|
| `bad_json` | воркер | Строка stdin не распарсилась как `UiCommand`. |
| `encode_command` | `worker-host` | Не удалось сериализовать команду (практически невозможно). |
| `stdin_write` | `worker-host` | Обрыв записи в stdin воркера. |
| `stdout_read` | `worker-host` | Ошибка чтения stdout воркера. |
| `bad_worker_output` | `worker-host` | В stdout воркера пришла не JSON-строка или не `WorkerEvent`. |
| `worker_exited` | `worker-host` | stdout закрылся неожиданно (воркер упал/вышел без `Shutdown`). |
| `not_loaded` | воркер | `Generate` до успешного `LoadModel` или после `UnloadModel`. |
| `busy` | воркер | Предыдущая генерация ещё не закрыта; одновременно допускается один `Generate`. |
| `spawn_failed` | воркер | Не удалось запустить поток генерации. |
| `request_failed` | `backend-openai` | Транспортная ошибка HTTP (DNS, отказ соединения, TLS, таймаут). |
| `http_<status>` | `backend-openai` | Сервер вернул не-2xx; например `http_401`. `message` берётся из JSON `error.message`, если он есть. |
| `stream_read` | `backend-openai` | Ошибка чтения SSE-потока. |
| `invalid_stream` | `backend-openai` | Очередной `data:`-чанк SSE не является ожидаемым JSON. |
| `stream_error` | `backend-openai` | Сервер прислал `data: {"error": …}` внутри потока. |
| `response_read` | `backend-openai` | Ошибка чтения тела не-SSE ответа. |
| `invalid_response` | `backend-openai` | Не-SSE ответ не распарсился как chat completion или не содержит `choices`. |

## 7. Особенности бэкендов

### `worker-mock`

- Отвечает на `Probe` → `Capabilities`: `backend: "mock"`, устройства `CUDA0` (8 GiB) и
  `CPU`, `supports_tensor_override: true`, `supports_kv_quant: true`.
- `LoadModel` эмулирует 10 шагов прогресса (`0.0 … 1.0`) и `Loaded`; длительности
  настраиваются переменными окружения:
  `NYARNESS_MOCK_LOAD_MS` (360), `NYARNESS_MOCK_PREFILL_MS` (40),
  `NYARNESS_MOCK_TOKEN_MS` (8).
- Раскладка памяти — синтетическая: 32 слоя, 4 GiB весов, KV =
  `n_ctx * 128 KiB` на все слои, compute 256 MiB при `n_gpu_layers > 0`;
  `n_gpu_layers` зажимается в `0..=32`, `exact_from_backend: false`.
- `Generate` проверяет загрузку, стримит куски фиксированной фразы (по одному
  «токену» на слово, с пробелами внутри кусков), поддерживает `max_tokens`, `stop`
  (суффикс уже сгенерированного текста), `Cancel` и `UnloadModel`.
  `prompt_tokens` = число слов в промпте (минимум 1); `eval_tokens` = число
  отправленных кусков; `kv_used_tokens = min(n_ctx, prompt_tokens + eval_tokens)`.
  Второй одновременный `Generate` получает `busy`.
- `Cancel` во время `LoadModel` игнорируется (загрузка завершается).
- При старте пишет строку в `stderr`; `stdout` содержит только события протокола.

### `backend-openai`

- Настраивается `OpenAiConfig`: `base_url` (нормализуется: хвостовые `/` и
  `/chat/completions` убираются; пустое значение → `https://api.openai.com/v1`),
  `api_key`, `model`, таймауты. Запрос идёт на `POST {base_url}/chat/completions`.
- `LoadModel` — логическая загрузка: сразу `Loaded` с пустой раскладкой
  (`total_layers: 0`, `devices: []`, `exact_from_backend: false`, `load_ms: 0`).
  Идентификатор удалённой модели задаётся `OpenAiConfig::model`; `LoadConfig::model_path`
  игнорируется. `devices` в `Capabilities` пуст, `supports_tensor_override` и
  `supports_kv_quant` — `false`.
- В тело запроса попадают только стандартные поля Chat Completions:
  `model`, `messages` (из `UiCommand::Generate::messages`, если передан непустой список,
  иначе `[{role:"user", content: prompt}]`), `stream: true`, `max_tokens`,
  `temperature`, `top_p`, а также `seed`, `stop` и `reasoning_effort`, если они заданы.
  `top_k`, `min_p`, `repeat_penalty` не отправляются.
- Ответ читается как SSE (`Content-Type: text/event-stream`): каждый непустой
  `data:`-чанк с `choices[0].delta.content` даёт `Token`, а с
  `choices[0].delta.reasoning_content` / `delta.reasoning` — `ReasoningToken`; `finish_reason` запоминается;
  `usage` (если есть) даёт точные `prompt_tokens`/`eval_tokens`; `data: [DONE]`
  завершает поток. Не-SSE JSON-ответ (`choices[0].message.content`) поддерживается как
  fallback и даёт один `Token`.
- Если сервер не прислал `usage`, `prompt_tokens = 0`, а `eval_tokens` равен числу
  отправленных непустых content-чанков (это приближение, а не подсчёт токенизатором).
- `kv_used_tokens` всегда `0`. Для SSE `prompt_ms` — время до первого токена (TTFT),
  `eval_ms` — время от первого токена до конца потока. Для не-SSE JSON `prompt_ms` —
  полное время ответа, `eval_ms = 0.0`.
- `stop_reason` для SSE: `"cancelled"` при отмене; иначе `finish_reason` сервера, если он
  был; иначе `"stop"` при полученном `[DONE]`; иначе `"eof"`. Для JSON-fallback —
  `finish_reason` сервера или `"stop"`.
- Таймауты: `connect_timeout` (соединение), `response_timeout` (до заголовков ответа),
  `read_timeout` (максимальная пауза между сетевыми чтениями). Глобального таймаута на
  всю генерацию нет. Отмена проверяется до запроса, между чтениями SSE и сразу после
  очередного чтения; если поток «молчит», отмена вступит в силу только при следующем
  чанке или по `read_timeout` (блокирующее чтение нельзя прервать извне).
- Ошибки не-2xx приходят как `error { code: "http_<status>" }`; `message` извлекается из
  `error.message` / `message` JSON-тела либо из усечённого текста тела. После любого
  `error` слот генерации освобождается, и следующий `Generate` не получает `busy`.

### `worker-llama` и `worker-prism`

Зарезервированы отдельными крейтами вне `workspace.members`; их контракт и правила
реализации описаны в `crates/worker-llama/README.md` и `crates/worker-prism/README.md`.
Они обязаны соблюдать этот документ без исключений.

## 8. Изменение протокола

1. Меняем типы в `crates/core-ipc/src/protocol.rs` и тесты round-trip/точных `type`.
2. Обновляем этот документ и все затронутые драйверы в том же изменении.
3. Ломающие изменения (переименование/удаление поля, смена единиц или смысла,
   изменение `type`) несовместимы со старыми воркерами: обновляем UI и все воркеры
   синхронно. Новые необязательные поля допустимы, если старые читатели их игнорируют.
4. `stdout` воркера — всегда только протокол; это правило не имеет исключений.
