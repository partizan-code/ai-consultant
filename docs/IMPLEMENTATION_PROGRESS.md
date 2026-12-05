# Проверка готовности

[Главная](../README.md) · [Состояние и риски](ROADMAP.md) · [Запуск проверок](SETUP.md#проверки)

Актуально на 6 декабря 2026 года. Основные возможности первой версии реализованы.
Этот документ содержит текущую сводку готовности и границы проверки.

## Текущий этап: Sales Specialist в административном тестовом чате

Разработка выполнена локально в режиме DEVELOPMENT в `main` от
`0dcf1fdfd1ec3bb2454d7426d77f8f46c5d8611a`; исходные working tree и index были чистыми.
GitHub API подтвердил ожидаемый HEAD `main`; актуальные `AGENTS.md`
и `PYTHON_STANDARD.md` прочитаны из `partizan-code/codex-config`.
Ветка и upstream `origin/main` сохранены.

Тестовая фабрика `create_text_orchestrator()` регистрирует существующий
`SalesSpecialist` под ID `sales`; новый одноступенчатый `SALES_PLAN` добавлен
в allowlist. Маршрутизация после одного Decisions-вызова:

| Intent / условие | Workflow |
| --- | --- |
| `company_information`, `service` при допуске | Knowledge → Support |
| `sales` при допуске | Sales |
| `product`, `mixed`, `ambiguous`, недопуск, ожидаемая ошибка Decision | Legacy |

Прежние confidence, Noul и ambiguous thresholds, формула уверенности, Policy
и критерии классификации сохранены. Sales допускается без уточнения и нескольких
намерений, при достаточной уверенности и отсутствии высокой ambiguous probability.
Python проверяет контракт; противоречивое решение Sales возвращает Legacy.
Runtime, Orchestrator, Composer, Validator и сам специалист переиспользуются.
`ModelDialogue` применяет проверенные частичные обновления и отзывы Lead,
сохраняет остальные поля и добавляет ответ в history только после Validator.

В существующую форму «Настройки» и GET/PUT API добавлен `sales_system_prompt`:
default `DEFAULT_SALES_SYSTEM_PROMPT`, проверка `validate_sales_prompt()`, лимит
`SALES_PROMPT_MAX_CHARS` (12 000). Все значения проверяются до записи и сохраняются
одной транзакцией в таблице `settings`. Проверены default, изменение, использование
в следующем тестовом запросе, повторное чтение после перезапуска приложения,
отклонение пустого/длинного/нестрокового значения и атомарность ошибочного обновления.
Рабочая БД и сохранённые настройки пользователя не менялись.

Диагностика показывает этап Sales, `workflow_id=sales`, фактические токены,
стоимость и существующие Usage. Переданные документы показаны как контекст,
а не использованные Evidence. Новых диагностических payload нет; внутренние
промпты не раскрываются, диагностика не изменяет Lead и историю.
Карточка сохраняет семь существующих полей.

Изменённые файлы:

| Каталог | Файлы |
| --- | --- |
| `src/ai_consultant_bot/ai_core/` | `contracts.py`, `decision.py`, `routing.py`, `text_workflow.py` |
| `src/ai_consultant_bot/` | `admin.py`, `storage.py`, `web.py`, `model_sandbox.py`, `panel.py`, `model_sandbox_panel.py` |
| `tests/` | `test_sales_integration.py` (новый), `test_decision.py`, `test_panel.py`, `test_sales_specialist.py`, `test_text_workflow.py` |
| `docs/` | `ARCHITECTURE.md`, `ADMIN_PANEL.md`, `ROADMAP.md`, `IMPLEMENTATION_PROGRESS.md` |

Новые интеграционные проверки: **24 passed in 6.75s**. Итоговый полный
`mise run test`: **1215 passed in 130.50s**, без предупреждений pytest, Windows,
Python 3.13.18. В полном прогоне также проверен HTTP 409 при ошибке Sales или
несогласованном результате Composer: без ответа/состояния диалога, с Usage вызова.
Ruff lint и format-check всех 15 затронутых Python-файлов прошли.

MockTransport/ASGI проверяют маршруты и граничные пороги, однократное выполнение
Sales, прежний порядок Knowledge/Support, нормализацию категории, дополнение и
исправление размеров, бюджет и срок, отзыв данных, отказ от телефона и последующий
добровольный контакт. Проверены сохранение истории, частичного Lead и вывод Usage
через headless Streamlit AppTest. Самостоятельная production factory по-прежнему
регистрирует только Legacy. Сравнение с HEAD подтвердило неизменность `SCHEMA`
и Legacy `SYSTEM_PROMPT`; `processing.py`, `legacy.py`, `sales.py`, Knowledge,
Support, коннекторы, README и зависимости не менялись.

Проверки использовали временный test-plugin: запрет реальной сети AnyIO/HTTPX,
чтения проектных `.env`, рабочих data/logs/knowledge_base и SQLite вне временного
каталога (включая file URI). Настройки и секреты процесса очищены; каталоги
pytest/uv/mise изолированы. Для mise загружалась только проектная `mise.toml`,
глобальная и системная конфигурации пустые, hooks отключены. Пользовательская
`mise.local.toml` не загружалась и не менялась. Инструменты и зависимости
не устанавливались, `uv.lock` не менялся.

Границы: Sales подключён только через тестовый Workflow, общий для ModelDialogue
панели и существующего CLI; новый CLI не добавлялся. Production routing, SQLite
schema, Telegram и Bitrix24 не менялись. Реальные платные LLM-вызовы и браузерные
диалоги не выполнялись; macOS/Linux не проверялись. MockTransport подтверждает
контракты и обработку синтетических ответов, но не реальное качество классификации,
работы с возражениями и соблюдения Sales-инструкции. Следующий шаг — отдельная
приёмка реальных диалогов по [дорожной карте](ROADMAP.md).
Изменения локальные; staging, commit, push и fetch не выполнялись.

## Предыдущий этап: точность процедур и контекст Support K03/K05.2

Точечная коррекция выполнена локально в режиме DEVELOPMENT в `main` от
`fe2aac52be744cb3202292cde446673495192a5f`; исходные working tree и index были чистыми.
По повторной браузерной приёмке от 5 декабря 2026 года K01/K02/K04/K05.1/K06
прошли; K03 исказил процедуру, K05.2 добавил цену дивана к вопросу о доставке.

Изменён только текст default Support Prompt: отсылки разрешаются по истории
с сохранением предмета разговора; явно названный новый предмет имеет приоритет.
Наличие факта в Evidence само по себе не делает его нужным для ответа.
Смежные коммерческие сведения без запроса и каталог связанных предложений
исключаются инструкцией; уточнение предмета требуется при реальной неоднозначности.
Прямой вопрос о цене товара не запрещён. Программной фильтрации ответов нет.

Процедуры требуют точных названий действий, их порядка и существенных условий.
Согласование доставки и сборки, согласование отгрузки и выполнение
отгрузки/доставки разделены. Полная оплата по договору до выполнения
отгрузки/доставки не переносится на согласование даты без прямого основания
в Evidence. Правила заноса, сборки и отдельных платежей K06 сохранены.
Бизнес-факты и лимит ответа 450 символов в prompt не добавлялись и не менялись.

Локальные задачи `start`/`panel` выбирают `.env.development` и
`data/development.sqlite3`. Чтением временной копии SQLite установлено:
ключ `support_system_prompt` отсутствует, настроен default. Рабочая БД
не открывалась для записи, сохранённые настройки не менялись. Локальный backend
на `127.0.0.1:8000` недоступен при попытке чтения `/admin/settings`, поэтому
источник prompt уже запущенного процесса отдельно не подтверждён.

Синтетический K03 включает разделы оформления, оплаты и доставки, последовательность
уведомления/остатка/согласования доставки со сборкой и оплату до отгрузки и доставки.
K05.1/K05.2 проверены двумя сообщениями через ModelDialogue и административный API:
история доходит до Support, цена дивана остаётся в Evidence, ответ передаётся
без добавлений. Отдельно проверена обработка прямого вопроса о цене самого дивана.
Количество вызовов остаётся Decision → Planner → Support на каждое сообщение.

Целевые `tests/test_text_workflow.py` и `tests/test_support_integration.py`:
`130 passed in 9.93s` на Windows, Python 3.13.18, без предупреждений.
Ruff lint и format-check четырёх затронутых Python-файлов успешны.
Проверки запускались существующей `.venv` напрямую, без mise/uv, установки
зависимостей и hooks. Временная обвязка очищала настройки и секреты процесса,
блокировала внешнюю сеть, рабочие `.env`, data/logs/knowledge_base,
запись в проект и SQLite вне временного каталога; использованы MockTransport/ASGI.
Полный suite не запускался: рабочее изменение ограничено содержанием prompt
(исключение по пункту 1 правил проекта).

Реальная повторная генерация K03/K05.2 и проверка K06 ещё нужны после загрузки
обновлённого prompt в backend. MockTransport проверяет контекст, контракты
и обработку синтетических результатов, но не семантическое поведение LLM.
Запросов OpenRouter не было. При наличии override в другой среде новый текст
нужно применять вручную через настройки. Результаты предыдущей диагностики
сохранены в [отчёте по доставке](KNOWLEDGE_DELIVERY_CHECKS.md).

Decision/Jev/Policy, Query Planner, Retrieval, Evidence/JSON-контракты,
ResponseValidator, Orchestrator, Legacy, Production routing, база знаний,
SQLite schema и зависимости не менялись. macOS/Linux не проверялись;
reviewer не запускался. Изменения локальные; staging, commit, push и fetch
не выполнялись.

## Предыдущий опубликованный этап: контекст Legacy, полнота оплаты и семантика Noul

Этап опубликован в `87f4012`. Ниже сохранён отчёт на момент его разработки.

Разработка завершена локально 5 декабря 2026 года в `main`, исходный локальный и проверенный через
GitHub API HEAD — `af198a099163d38dda36ca6b609cc50a36ddf0fb`. Дерево до разработки
было чистым; предыдущие изменения опубликованы. Изменения этого этапа остаются
локальными: staging, commit, push, fetch и изменение GitHub не выполнялись.

Причина D09.2: дополнительная инструкция включалась только при `intent=ambiguous`,
поэтому `service`, confidence 0.62 и Noul уточнения 0.57 оставались без защиты
фокуса. Теперь тестовый Legacy получает её при `ambiguous` **или** положительном
`needs_clarification`. Текущий явно названный предмет имеет приоритет; отсылки
разрешаются по истории. Понятный предмет при неизвестной точной цене не требует
повторного выяснения темы. Инструкция запрещает альтернативную цену дивана при
продолжении о доставке, повтор известных характеристик, ненужную квалификацию
и замену цены модели стартовым бюджетом категории.

Тестовая фабрика всегда передаёт отдельные правила полноты оплаты из `consultation.py`
через существующий `system_prompt_extension`. Общий `SYSTEM_PROMPT` сохранён.
В текущей [базе LEX’S](../knowledge_base/LEXS_knowledge_base.md#оплата) подтверждены:
50% при заключении договора, остаток после уведомления о готовности до согласования
отгрузки, доставка после полной оплаты (D14); Халва на 2 месяца без переплаты
и первого взноса с подтверждением применимости к конкретному заказу (D16).
Суммы и сроки не дублируются в инструкции. Узкие вопросы требуют краткого ответа
по одному пункту; обычная оплата и конкретная банковская программа разделены,
перенос условий Халвы на другие программы и обещание одобрения запрещены.

Стандартная Decision Policy и инструкции вопросов Noul уточнены:

- `needs_clarification` — данных недостаточно для определения предмета и выбора
  Workflow; недостающий адрес или комплектация для выполнения понятной задачи
  сами по себе не означают неопределённость маршрута.
- `multiple_intents` — самостоятельные намерения для разных компетенций или
  маршрутов. Возможность и стоимость доставки — одна задача; подбор дивана
  и отдельный вопрос об адресе салона — разные намерения.

Формат инструкций типизированных вопросов сверен с
[официальным контрактом OpenRouter](https://openrouter.ai/docs/api/api-reference/alphadecisions/submit-a-decisions-request).

Пороги confidence 0.80 и положительного Noul 0.5, формула TypeSafe, Choice/Noul,
allowlist и `apply_decision_thresholds()` сохранены. Уточняется смысл оцениваемых
вопросов; защитные условия допуска в Knowledge не обходятся. Например, синтетическое
`company_information`, confidence 1.0, Noul 0.10/0.05 проходит в Knowledge → Support;
`service`, confidence 0.99 и Noul 0.10/0.05 также проходит, но при Noul уточнения
или нескольких намерений 0.5 остаётся в Legacy. `product`, `mixed`, `ambiguous`,
низкий/недоступный confidence и сочетания блокирующих условий сохраняют Legacy
с полным набором причин.

`config.py` и `admin.py` менять не потребовалось: при отсутствующем ключе
`decision_policy` существующий `read_settings()` возвращает обновлённый default
без записи в SQLite. Пользовательская Policy сохраняется и переживает перезапуск.
Инструкции Noul обновляются также при переопределённой Policy, но противоречащий
им текст может влиять на качество. Рабочие SQLite и серверные настройки не читались;
наличие старой пользовательской Policy на сервере не проверено. Безопасный порядок
ручного обновления через панель описан в [настройках](ADMIN_PANEL.md#состояние-и-настройки).
Автоматической перезаписи, миграции и новых настроек нет.

Production `create_orchestrator()`, `LegacyAgentRouter`, prompt/parser, ResponseValidator,
processing, Planner/Support, API transport, confidence и схема SQLite сохранены.
AST семи защищённых определений и содержимое 14 защищённых файлов сравнены с HEAD.
Production и обычный Legacy получают прежний prompt; контекстное расширение
не включается для `product` без положительного Noul.

### Проверки и границы результата

Целевые проверки Legacy, consultation, Decision/diagnostics, AI Core, Workflow,
ModelDialogue, административного чата и Support: `389 passed in 34.78s`.
После дополнения проверки сохранённой Policy отдельно выполнены сценарии wire,
настроек и миграции на временной SQLite: `6 passed in 5.91s`.

| Итоговая проверка на Windows, Python 3.13.18 | Результат |
| --- | --- |
| Полный `mise run test` после всех функциональных изменений | `846 passed in 146.11s (0:02:26)`, без предупреждений |
| `mise run lint` | `All checks passed!` |
| `mise run format-check` | `91 files already formatted` |
| Защищённые AST и файлы относительно исходного HEAD | 7 определений и 14 файлов без изменений |
| Согласованность Markdown и локальных ссылок трёх документов | 58 ссылок и якорей, успешно |
| `git diff --check` | Успешно |

Добавлены 22 регрессионных сценария. После успешного полного прогона менялась
только документация; Python-проверки повторно не запускались.

Проверены D09.2 двумя последовательными сообщениями через `ModelDialogue` →
`create_text_orchestrator()` с MockTransport, продолжения о БРУНО, явная смена темы,
пустой контекст, узкие и полные вопросы об оплате/Халве, другая банковская программа,
передача обновлённых определений в Decisions request и приоритет сохранённой Policy.
Маршрутизатор не подменялся; синтетические ответы проходят parser/Composer/Validator.
Использованы синтетические настройки, MockTransport/ASGI, AppTest, временные SQLite,
uv offline/--no-sync и существующая `.venv`; зависимости не устанавливались.
Внешняя временная обвязка блокирует внешние socket-соединения, доступ к рабочим
`.env`, data/logs и SQLite вне временного каталога. Hooks mise отключены,
system/global configs пустые, cache/temp вынесены из проекта.

Промежуточные сбои были вызваны временной обвязкой изоляции на Windows: внутренний
socketpair asyncio, разбор пути pytest, короткие имена каталогов и SQLite file URI.
Обвязка исправлена, код проекта ради этих сбоев не менялся.
Предварительный полный прогон дал `844 passed, 2 failed` из-за проверки file URI;
после её исправления итоговый полный прогон успешен, как указано выше.

Изменены файлы:

- `src/ai_consultant_bot/ai_core/`: `decision.py`, `legacy.py`, `text_workflow.py`.
- `src/ai_consultant_bot/consultation.py`.
- `tests/`: `test_legacy_ambiguous.py`, `test_consultation.py`, `test_decision.py`,
  `test_decision_diagnostics.py`.
- `docs/`: `ARCHITECTURE.md`, `ADMIN_PANEL.md`, `IMPLEMENTATION_PROGRESS.md`.

Реальное качество ответов D09.2/D14/D16 и значения Noul требуют браузерной приёмки:
MockTransport задаёт ответы модели, проверяя инструкции и интеграцию. Контрольные
сценарии N01–N08 и ожидаемые результаты сохранены в
[инструкции панели](ADMIN_PANEL.md#закреплённый-тестовый-чат). Для N01–N04/N07
Knowledge допустим только при фактическом выполнении всех защитных условий;
для N05–N06 сохраняется Legacy. Реальные API, Production/VPS, платные запросы
и браузерная приёмка в этом этапе не выполнялись. macOS/Linux не проверялись.

## Предыдущий опубликованный этап: причины маршрутизации и неоднозначные обращения Legacy

Этап впоследствии опубликован в `af198a0`. Ниже сохранён отчёт его разработки;
упоминание ожидания публикации относится к моменту завершения того этапа.

Разработка завершена локально 5 декабря 2026 года в `main`, исходный HEAD —
`35705a18cd5975242488673a07a5ea794c7c0dc3`. Дерево до разработки было чистым.
Staging, commit, push, fetch и обращения к GitHub в этой задаче не выполнялись;
изменения ожидают отдельного решения владельца о публикации.

В `RoutingDecision` добавлен типизированный кортеж `routing_reasons`.
`apply_decision_thresholds()` собирает все сработавшие ограничения и на их основе
выбирает Workflow; UI и diagnostics не повторяют условия. Высокий confidence
не отменяет ограничения Noul, probability ambiguous и типа Intent. Пороги 0.80/0.5,
формула confidence, Decision Policy и транспорт Jev сохранены.
`workflow_trace()` и «Работа агентов» показывают оба Noul, probability ambiguous,
reason_code, все причины выбора Workflow и безопасный error_code. Отсутствие значения
не подменяется нулём. Показатели не записываются в SQLite, историю или логи.

Только фабрика тестового Workflow включает дополнительную инструкцию Legacy для
`intent=ambiguous`: разрешить предмет по текущему сообщению и истории; при нехватке
контекста уточнить его до цен и продажной квалификации. Known Lead и knowledge
не дают права самостоятельно выбрать предмет. При понятной отсылке разговор
продолжается без повторного уточнения. Общий `SYSTEM_PROMPT`, production factory
и `LegacyAgentRouter` сравнены с исходным HEAD и не изменены. README, processing,
OpenRouter transport, Decisions contracts, Planner, Support и схема SQLite не менялись.

### Результаты автономных проверок

| Проверка на Windows, Python 3.13.18 | Результат |
| --- | --- |
| Целевые Decision, diagnostics/AppTest, Legacy, consultation, AI Core, Workflow, CLI, sandbox chat, Support integration и панель | `442 passed in 72.22s` |
| Полный `mise run test` после функциональных изменений | `824 passed in 104.93s`, без предупреждений |
| `mise run lint` | `All checks passed!` |
| `mise run format-check` | `91 files already formatted` |
| Сравнение AST SYSTEM_PROMPT, production factory и LegacyAgentRouter с HEAD | Без изменений |
| Структура Markdown, локальные ссылки и заголовки трёх затронутых документов | 54 ссылки, успешно |
| `git diff --check` | Успешно |

Добавлены 30 регрессионных сценариев. Проверены успешный допуск, отдельные пороги,
все ограничения одновременно, отсутствующие probabilities/confidence, ошибки и
refusal, совпадение причин с фактически исполненными шагами и отображение в AppTest.
Проверены prompt и передача контекста T15 с пустой историей, продолжений о БРУНО
и доставке, другого неоднозначного вопроса и смены предмета в текущем сообщении.
Синтетические ответы проходят parser/Composer/Validator; Lead и признаки диалога
сохраняются, неподтверждённый Lead и некорректный результат отклоняются, ошибки
не изменяют состояние, completion_received сохраняется. Административный маршрут
также проверяет наличие инструкции; production и обычный Legacy её не получают.

Использованы MockTransport, ASGI, синтетические настройки, временные SQLite и
Streamlit AppTest. Запуск через существующие mise/uv/.venv, без синхронизации и
установки зависимостей: uv offline/--no-sync, отдельные temp/cache, без bytecode
и pytest cacheprovider, с отключёнными hooks и пустыми system/global configs mise.
Рабочие .env, базы, Production/VPS и реальные внешние API не использовались.

Изменённые файлы (относительно корня):

- `src/ai_consultant_bot/ai_core/`: `contracts.py`, `decision.py`, `diagnostics.py`,
  `legacy.py`, `routing.py`, `text_workflow.py`.
- `src/ai_consultant_bot/`: `consultation.py`, `model_sandbox_panel.py`.
- `tests/`: новые `test_decision_diagnostics.py`, `test_legacy_ambiguous.py`,
  дополнены `test_consultation.py`, `test_sandbox_chat.py`.
- `docs/`: `ARCHITECTURE.md`, `ADMIN_PANEL.md`, `IMPLEMENTATION_PROGRESS.md`.

Ограничение: mocks подтверждают сформированный prompt и интеграцию, но ответы
модели заданы синтетически. Реальное устранение предположения о диване в T15 и
разрешение контекстных продолжений требуют ручной приёмки. T20 разделён на
T20-A (изготовление) и T20-B (доставка готового дивана); формулировки и критерии
сохранены в [инструкции панели](ADMIN_PANEL.md#закреплённый-тестовый-чат).
Decision Policy по одному результату T20 не менялась. Браузерная визуальная
проверка и проверки macOS/Linux не выполнялись.

## Предыдущий опубликованный этап: Jev через OpenRouter Decisions API

Миграция Decision Layer на Jev и финализация confidence/Planner Diagnostics
завершены и опубликованы в `main`. Фактический HEAD GitHub, проверенный
5 декабря 2026 года через API ветки, —
[`bbe89f76b060124da9f8bfd9bf389bb6972cd338`](https://github.com/partizan-code/ai-consultant/commit/bbe89f76b060124da9f8bfd9bf389bb6972cd338).

Последовательность опубликованных этапов подтверждена историей GitHub:

1. [`c5a7daadf7d0fd16f81612545c5b2f4647e9ca0a`](https://github.com/partizan-code/ai-consultant/commit/c5a7daadf7d0fd16f81612545c5b2f4647e9ca0a) — завершена миграция Decision Layer на Jev.
2. [`bbe89f76b060124da9f8bfd9bf389bb6972cd338`](https://github.com/partizan-code/ai-consultant/commit/bbe89f76b060124da9f8bfd9bf389bb6972cd338) — завершена финализация confidence и Planner Diagnostics; непосредственный потомок коммита миграции.

Локальная проверка 5 декабря 2026 года подтвердила, что `main`, `HEAD` и
`origin/main` указывают на `bbe89f7`; дерево перед актуализацией этого документа
было чистым. Remote refs не обновлялись; состояние GitHub проверено отдельно через API.

Опубликованная финализация включает:

- Choice confidence рассчитывается по формуле TypeSafe при отсутствии возвращённого
  значения; добавлены проверки приоритета, границы 0.80 и неизвестной модели.
- Planner передаёт типизированный статус внутри Knowledge; успешное планирование
  и fallback на исходный очищенный текст различаются в «Работе агентов» без данных
  клиента, записи в историю или SQLite.
- README разделяет production Legacy и тестовый Workflow Jev; уточнены схема,
  архитектурное описание и документация панели.

Повторная проверка GitHub API 5 декабря 2026 года: GitHub Actions — 0 запусков
в репозитории и для опубликованного HEAD; Check Runs — 0, Commit Statuses — 0
для `bbe89f7`. Результаты CI отсутствуют; это не ошибка тестирования
и не подтверждение успешного CI. Незавершённая ручная приёмка перечислена ниже.

### Проверки финализации

Сохранены результаты предыдущего локального отчёта финализации. При текущей
актуализации документа прогоны Python и Ruff не повторялись.

| Проверка на Windows, Python 3.13.18 | Фактический результат |
| --- | --- |
| Целевые `test_decision.py`, `test_text_workflow.py`, `test_sandbox_chat.py`, `test_support_integration.py` и AppTest диагностики из `test_panel.py` | `254 passed in 12.58s` |
| Полный `mise run test` на итоговом Python-коде | `794 passed in 86.16s (0:01:26)`, без предупреждений |
| `mise run lint` | `All checks passed!` |
| `mise run format-check` | `89 files already formatted` |
| Структура Markdown и локальные ссылки четырёх изменённых документов | 73 ссылки, успешно |
| `git diff --check` | Успешно |

Добавлены 29 регрессионных сценариев. Проверены возвращённый и вычисленный
confidence, отсутствие данных, распределения и граница порога, неизвестная модель,
прежняя граница Noul, статусы Planner после успешного ответа, HTTP/timeout/transport,
ошибок JSON и формата, внутренние исключения и отмена на разных стадиях. Проверены
порядок Workflow, completion_received, отсутствие Planner в Legacy, безопасный
состав диагностики, отсутствие её в истории и временной SQLite, отображение обоих
статусов в панели и отличие от перехода Decision в Legacy.

Прогоны выполнены локально существующими mise + uv и `.venv`, без установки зависимостей:
`uv run --no-sync`, `UV_OFFLINE=true`, отдельные временные каталоги cache и pytest,
отключённые cacheprovider и запись bytecode, пустые временные system/global
конфигурации mise и отключённые hooks. Использовались синтетические данные,
MockTransport, ASGI и Streamlit AppTest; рабочие `.env`, базы и VPS не использовались.
Первый целевой прогон выявил погрешность синтетического равномерного распределения:
исправлены тестовые значения, строгая проверка победителя не ослаблялась. Итоговые
целевой и полный прогоны успешны. После полного прогона менялась только эта сводка.

### Реализация опубликованной миграции

Исходный HEAD миграции — `7707468`. Предыдущая минимизация Decision Context и
обработка неожиданных ошибок сохранены. Новый путь работает только в административном тестовом чате и CLI
`model-test`. Production-очередь и подсказки продолжают использовать прежнюю
фабрику Legacy, модель `model`, prompt/parser, Lead и механизм отправки.

`OpenRouterClient.decisions()` отправляет POST на `/api/alpha/decisions` через
существующий HTTP-клиент, с тем же OpenRouter API Key, transport, proxy и тайм-аутами.
URL строится централизованно вне `/api/v1`. Payload: только model/state/questions,
без messages/max_tokens/temperature/stream. SDK TypeSafe, отдельного ключа,
новых внешних сервисов и зависимостей нет.

В одном запросе: `primary_intent` Choice (company_information/service/sales/product/
mixed/ambiguous), `needs_clarification` Noul, `multiple_intents` Noul.
Типизированные контракты проверяют ключи, примитивы, Choice, числа и probabilities;
Score/Box зарезервированы без реализации. `DecisionsResponse` содержит обязательные
model/answers/usage, необязательные id/provider; usage сохраняет input/output tokens,
необязательный cost и дополнительные JSON-поля. Ответ и эффективный confidence
передаются в DecisionResult. Формат и полный синтетический пример ответа —
в [архитектуре](ARCHITECTURE.md#decision-layer-и-правила-workflow); реальные платные
запросы для получения примера не выполнялись.

Python допускает Knowledge/Support только для company_information/service при
достаточной уверенности. Остальные намерения, уточнение, несколько намерений,
низкая уверенность, отказ и ожидаемые ошибки идут в Legacy. Все пороговые решения
сосредоточены в одной функции: Choice confidence >= `decision_min_confidence`,
по умолчанию 0.80. После финализации возвращённый проверенный confidence Jev имеет
приоритет; при его отсутствии применяется `(p_max - 1/n) / (1 - 1/n)` из полного
проверенного распределения по [формуле TypeSafe](https://docs.typesafe.ai/confidence).
При шести категориях `p_max = 0.80` даёт 0.76 и Legacy, `p_max = 5/6` даёт 0.80
и проходит порог. При отсутствии пригодных данных или неизвестной семантике модели
выбирается Legacy. Для Noul положительный результат >= 0.5.
Confidence не гарантирует правильность. Окончательные пороги требуют размеченных
диалогов LEX'S; качество реальной классификации автономными mocks не подтверждено.

Jev не формирует knowledge_queries. В Knowledge выделен генеративный
KnowledgeQueryPlanner: Chat Completions, Support Model или основная модель,
очищенное сообщение и ограниченная история, отдельный настраиваемый prompt,
строгий JSON с 1–3 запросами до 200 символов. Python Retrieval сохраняет прежний
backend и максимум четыре фрагмента. При ожидаемой ошибке Planner используются
ограниченные исходные очищенные фрагменты сообщения и истории, без выдуманных
переформулировок. На Legacy Planner не вызывается.
После финализации статус `planned`/`original_text_fallback` передаётся внутри
Knowledge в диагностику панели, отдельно от fallback Decision в Legacy.

Цепочки: Jev → Planner → Retrieval → Support → Composer → Validator (три модельных
вызова) и Jev → Legacy → Composer → Validator (два). Дополнительные стоимость и
задержка Planner отражены в документации и тайм-ауте панели. Диагностика показывает
фактические model/provider, confidence, intent/workflow, input tokens и cost из
OpenRouter usage при наличии; стоимость по токенам самостоятельно не вычисляется.
Стоимость Planner/Support и суммарный денежный учёт пока не добавлены.

В «Настройках»: Decision Model (OpenRouter Decisions API), minimum confidence,
Decision Policy, Knowledge Query Planner Prompt, Support Model, Support System Prompt
и прежняя основная модель Legacy. Значения сохраняются атомарно в settings,
переживают перезапуск, применяются к следующему запросу без рестарта. Старые
SQLite работают без новых таблиц/миграций. `decision_model`, `decision_max_tokens`,
`decision_system_prompt` сохраняются в БД, но не используются новым Decision Layer.
CLI поддерживает MODEL_TEST_DECISION_API_MODEL и MODEL_TEST_DECISION_MIN_CONFIDENCE;
старый MODEL_TEST_DECISION_MODEL игнорируется. MODEL_TEST_MODEL/SUPPORT_MODEL сохранены.
Локальные файлы с реальными ключами, рабочая БД и база знаний не изменялись.

Сохранены redaction до обрезки, до 12 реплик/6000 символов истории, исключение дубля
текущего сообщения, отсутствие Lead и внутренних ID в state. Оригинальный AgentRequest
не меняется; Support/Legacy получают исходный контекст. Это минимизация, не полная
анонимизация. В логах отсутствуют state, история, вопросы, промпты, сырые ответы и
тексты исключений. Неожиданные ошибки останавливают цепочку через существующую
границу ошибок с безопасным кодом; CancelledError распространяется. Ожидаемые ошибки
не повторяют запрос. completion_received сохраняется, в том числе при отклонённом
ответе HTTP 200 и последующей ошибке. Тестовые запросы не пишут api_calls; прежний
production accounting и учёт одного обращения не изменены.

### Проверки исходной миграции до финализации

| Проверка на Windows, Python 3.13.18 | Результат |
| --- | --- |
| Целевой `tests/test_decision.py` | 102 passed, 3.69 с |
| Целевые ModelDialogue, настройки панели и Decision | 167 passed, 52.21 с до последних дополнительных сценариев |
| Итоговый `mise run test` на итоговом коде приложения | 765 passed, 83.06 с, без предупреждений |
| Финальный `tests/test_text_workflow.py` после уточнения mocks сброса и production isolation | 90 passed, 1.12 с; код приложения после полного прогона не менялся |
| `mise run lint` | Успешно, весь проект |
| `mise run format-check` | Успешно, 89 Python-файлов |
| `git diff --check`, локальные ссылки затронутой документации | Успешно |

Проверены точный endpoint/auth/payload и общий transport, все intent, пороги,
отсутствие optional confidence/cost, malformed/unknown/refusal/missing answers,
HTTP/timeout/transport/invalid JSON, отмена и внутренние исключения, сохранение
usage, исходного контекста и completion. Проверены Planner/Support models, fallback
retrieval по исходному вопросу, отсутствие Planner в Legacy и Decisions в production,
горячие атомарные настройки, старые ключи SQLite, диагностика и отсутствие клиентских
записей/статистики. Полный набор включает прежние Legacy, Support, Knowledge,
Composer/Validator, ModelDialogue, CLI, коннекторы, очереди, отправки и миграции.

При первых запусках выявлены ограничения прав на существующие temp/cache pytest,
неверная передача Windows-пути через PYTEST_ADDOPTS, устаревшие mocks и недостающий
импорт в новых тестах; исправлены до успешного итогового прогона. Проверки использовали
новые временные каталоги и SQLite, MockTransport/ASGI/Streamlit AppTest. Hooks и
глобальная конфигурация mise изолированы, uv offline/--no-sync; рабочие .env, VPS и
реальные внешние API не использовались. Браузерная визуальная проверка и macOS/Linux
не выполнялись. Retrieval остаётся лексическим; качество Jev, запросов Planner,
русскоязычных ответов и устойчивость к injection требуют отдельной ручной приёмки.

Изменённые файлы (относительно корня):

- `src/ai_consultant_bot/decisions.py` (новый), `openrouter.py`, `config.py`.
- `src/ai_consultant_bot/ai_core/decision.py`, `query_planner.py` (новый),
  `contracts.py`, `routing.py`, `knowledge.py`, `text_workflow.py`, `diagnostics.py`.
- `src/ai_consultant_bot/admin.py`, `web.py`, `storage.py`, `panel.py`,
  `model_sandbox.py`, `model_sandbox_panel.py`.
- `tests/decision_fixtures.py`, `test_decision.py`, `test_text_workflow.py`,
  `test_support_integration.py`, `test_model_sandbox.py`, `test_sandbox_chat.py`, `test_panel.py`.
- `docs/ARCHITECTURE.md`, `ADMIN_PANEL.md`, `ROADMAP.md`, `SETUP.md`, `IMPLEMENTATION_PROGRESS.md`.

### Оставшиеся ограничения и ручная приёмка

- Реальные запросы к Jev через OpenRouter не подтверждены.
- Production не переведён на Jev и продолжает использовать Legacy.
- Ручная приёмка качества классификации не проведена.
- Калибровка `decision_min_confidence` на размеченных диалогах LEX'S не выполнена.
- Качество Knowledge Query Planner на реальных обращениях не подтверждено.
- Устойчивость к prompt injection требует отдельной проверки.

Ближайшая задача — ручная приёмка Jev, Planner и Support, качества русскоязычных
ответов, калибровка порогов, браузерная проверка диагностики и проверка macOS/Linux
по [дорожной карте](ROADMAP.md).

## Предыдущий этап: текстовый Workflow

Реализована первая последовательная цепочка Knowledge → Support → Composer → Validator.
Она используется административным тестовым чатом и CLI `model-test` через отдельную
фабрику Text Workflow Orchestrator. Production-очередь и подсказки остаются на
`LegacyConsultationAgent`, с прежними `SYSTEM_PROMPT`, парсером, `Lead` и `cleared_fields`.
Рабочая база, VPS и реальные API в этом этапе не использовались.

`AgentResult.output` — типизированный Union: `LegacyConsultationOutput`,
`KnowledgeOutput`, `SupportOutput`. `WorkflowPlan` содержит упорядоченные шаги;
Orchestrator передаёт результаты следующему специалисту и останавливается при
технической ошибке. Composer сохраняет источники и метаданные, Validator проверяет
структуру, статус, текст, длину и ссылки. Уточнение и недостаточность информации —
допустимые ответы Support. Некорректный JSON или неизвестные ID не выходят в чат.

Knowledge выполняет детерминированный поиск по существующим документам: русские
формы, сервисные синонимы, слова и фразы, Markdown-заголовки, ранжирование и лимиты
до четырёх фрагментов по 1000 символов. При отсутствии данных возвращает пустой
успешный результат. Support получает только найденные evidence в LLM-промпте,
использует выбранную модель и один вызов существующего `OpenRouterClient.complete()`.
Продажные, смешанные и неясные запросы остаются на Legacy.

В «Настройках» панели доступен отдельный `support_system_prompt`: непустая строка
до 12 000 символов, сохранение в существующей таблице `settings`, применение backend
на следующем запросе без рестарта. Сохранение модели и промпта атомарно; неверное
значение не меняет ни одно поле. Инструкция и клиентский контекст не логируются.
CLI использует тот же Orchestrator и промпт по умолчанию, без доступа к серверной БД.

Добавлены отдельные `request_id`, `conversation_id`, `session_id`,
`session_generation`. Для Umnico логическая переписка определяется общей группой
connector, account, lead, integration, а не исходным каналом. Тестовый чат сохраняет
сессию между сообщениями; очистка меняет session ID и поколение, очищает историю
и заявку. Поздний результат прежнего состояния отклоняется. Support сохраняет
поля клиента; операции с Lead применяются только для Legacy Consultation.
Новых зависимостей, таблиц SQLite и интеграций нет. README и база знаний не изменены.
Контракты, модули и семантика ID описаны в [архитектуре](ARCHITECTURE.md#ai-core-и-переходный-orchestrator).

Независимый коннектор Umnico остаётся выключенным по умолчанию. Сохраняются
настройки без рестарта, серверное хранение секретов и изоляция подключений;
для старой SQLite подготовлена [явная миграция](MIGRATION_CONNECTORS.md).
В чатах панели сохраняется мгновенное отображение отправляемого текста со статусом
ожидания и очисткой временного сообщения при ошибке.

| Проверка на Windows, Python 3.13.18 | Результат |
| --- | --- |
| Исходный `mise run test` до изменений | 550 тестов прошли |
| Целевые проверки ядра, очереди, ModelDialogue и административного API | 154 теста прошли |
| Промежуточные проверки новых специалистов, API и панели | 168 тестов прошли |
| Итоговый `mise run test` после уточнения смешанных маршрутов | 655 тестов прошли, без предупреждений |
| `mise run lint` | Успешно, весь проект |
| `mise run format-check` | Успешно, 82 Python-файла |
| Проверка локальных ссылок документации, `git diff --check`, diff и новых файлов на секреты | Успешно |

Добавлены 105 проверок значимых сценариев: поиск, ранжирование и привязка источников,
ограничение фрагментов, пустая выдача, строгие payload и JSON, порядок специалистов,
передача evidence, остановка при ошибке, безопасные уточнения, отклонение неизвестных
ссылок и непроверенного текста, консервативная маршрутизация, сохранение промпта
после перезапуска, применение без рестарта, отсутствие промпта в логах, группировка
переписок, сохранение и смена ID сессии, отбрасывание позднего результата и изоляция
параллельных сессий. API и CLI проверены с подменённым OpenRouter.

Полный набор включает прежние проверки сохранения и очистки полей заявки,
учёта API-вызовов (в том числе после полученного, но отклонённого completion),
паузы, комментариев, устаревших заданий, `jobs.generation`, дедупликации,
неопределённых отправок, восстановления, коннекторов и миграций на временных базах.
AppTest проверяет редактирование Support prompt, сохранение несохранённого ввода
при обновлениях и идентичность сессии при очистке тестового чата.

Прогоны выполнены через существующие mise + uv и `.venv`, с `--no-sync` и
`UV_OFFLINE=true`. Кеш uv и `--basetemp` pytest вынесены во временные каталоги,
cacheprovider отключён. Глобальные настройки и hooks mise изолированы пустой
временной конфигурацией. Установка и синхронизация зависимостей не выполнялись,
`uv.lock` не менялся. Тесты использовали синтетические настройки, MockTransport,
ASGI и AppTest без слушающих сокетов, временные SQLite. Рабочие `.env` не читались.
JavaScript не менялся; его отдельный набор в этом этапе не повторялся.

Качество реальных ответов модели, браузерная визуальная приёмка и работа на
macOS/Linux не проверялись. Лексический поиск и временный Router не заменяют
семантического понимания: неясные продолжения направляются в Legacy.
**Корректные evidence IDs не доказывают смысловую достоверность каждой фразы.**
Достоверность исходных бизнес-материалов и следование реальной модели инструкциям
требуют отдельной приёмки. Семантический Validator, постоянная память, Sales,
Product, Vision, Telegram и Bitrix24 не реализовывались. Ближайшие этапы —
Sales и простые текстовые сценарии, затем Telegram Internal Testing;
полная последовательность — в [дорожной карте](ROADMAP.md).

Изменённые файлы этого этапа:

- AI Core: [contracts.py](../src/ai_consultant_bot/ai_core/contracts.py),
  [legacy.py](../src/ai_consultant_bot/ai_core/legacy.py),
  [orchestrator.py](../src/ai_consultant_bot/ai_core/orchestrator.py),
  [responses.py](../src/ai_consultant_bot/ai_core/responses.py),
  [routing.py](../src/ai_consultant_bot/ai_core/routing.py),
  [runtime.py](../src/ai_consultant_bot/ai_core/runtime.py),
  новые [knowledge.py](../src/ai_consultant_bot/ai_core/knowledge.py),
  [support.py](../src/ai_consultant_bot/ai_core/support.py),
  [text_workflow.py](../src/ai_consultant_bot/ai_core/text_workflow.py).
- Интеграция: [admin.py](../src/ai_consultant_bot/admin.py),
  [web.py](../src/ai_consultant_bot/web.py),
  [panel.py](../src/ai_consultant_bot/panel.py),
  [model_sandbox.py](../src/ai_consultant_bot/model_sandbox.py),
  [model_sandbox_panel.py](../src/ai_consultant_bot/model_sandbox_panel.py),
  [processing.py](../src/ai_consultant_bot/processing.py),
  [storage.py](../src/ai_consultant_bot/storage.py).
- Тесты: [test_ai_core.py](../tests/test_ai_core.py),
  [test_panel.py](../tests/test_panel.py), новые
  [test_text_workflow.py](../tests/test_text_workflow.py),
  [test_support_integration.py](../tests/test_support_integration.py).
- Документация: [ARCHITECTURE.md](ARCHITECTURE.md),
  [ROADMAP.md](ROADMAP.md), [IMPLEMENTATION_PROGRESS.md](IMPLEMENTATION_PROGRESS.md).

На момент завершения этого предыдущего этапа изменения оставались локально на
`main`, исходный HEAD — `d1445d4`; commit, push, merge и создание PR тогда
не выполнялись, удалённое состояние не обновлялось. Это историческое состояние;
актуальный опубликованный статус указан в начале документа.

## Проверки предыдущего развёрнутого релиза

Зафиксированный полный автономный прогон Python-кода для прежнего релиза `7179303`,
развёрнутого в staging и production:

| Проверка | Результат |
| --- | --- |
| Python: backend, интеграции и панель | 476 тестов прошли через `mise run test` |
| JavaScript: прокрутка и клавиатура переписки | 27 тестов прошли |
| Ruff lint и format-check | Успешно |

Python-проверки выполнены на Python 3.13.18 через существующие mise + uv и
`.venv`, без синхронизации зависимостей и изменения lockfile. Ruff проверял
весь проект через `mise run lint` и `mise run format-check`. JavaScript-прогон:
`node --test tests/chat_scroll.test.cjs tests/chat_keyboard.test.cjs`.

Тесты выполнялись с синтетическими данными, временными базами и подменёнными
HTTP-транспортами либо перехватом соединения до сетевого ввода-вывода;
рабочая БД, `.env` и реальные API не использовались.

Добавлены проверки серверной конфигурации, запрета внешних API на staging,
прокси только для OpenRouter, отсутствия прямого обхода при его отказе,
приоритета подменённого транспорта и безопасных ошибок валидации URL прокси.

Реализованы подсказки менеджеру на паузе и автоответы активного бота в Direct.
Новые переписки создаются на паузе. Убраны одобрение ответов и глобальный режим;
подсказка запрашивается только кнопкой «Использовать подсказку» и сразу заменяет
текст редактора без подтверждения. Предпросмотр, хранение подсказок и фоновая генерация
на паузе удалены. API возвращает текст подсказки отдельным POST-запросом.
Тесты проверяют генерацию по нажатию, замену непустого редактора, сохранение текста
при ошибке, отсутствие генерации по таймеру, отмену устаревшей работы и ручную отправку.

Отдельная [миграция](MIGRATION_SUGGESTIONS.md) проверена на временной SQLite:
сохранение сообщений, заявок и попыток отправки, перенос активности,
идемпотентность и откат при ошибке ссылочной целостности. На рабочей базе
миграция не запускалась. Новое размещение панели проверено через AppTest;
полная визуальная приёмка обновлённого интерфейса в браузере ещё не проводилась.
Функциональная серверная проверка панели описана ниже.

Панель обновляет данные открытого раздела каждые 10 секунд без отдельной кнопки.
История переписки имеет отдельный интервал 3 секунды. После ручной отправки
она обновляется сразу, показывает последние сообщения и запускает
свой таймер заново. Принятый ответ виден до webhook без дублирования после подтверждения.
В ленте последние 50 сохранённых сообщений без переключателя страниц;
сообщения клиента слева, ответы справа. Подсказка выделена зелёным,
в редакторе обновлён плейсхолдер, уведомление об успешной отправке убрано.
Автопрокрутка отличает ручную прокрутку от сброса позиции при перерисовке
и повторно подключается при замене контейнера истории. Автономные проверки
покрывают временно пустую историю, новые сообщения и сохранение позиции при чтении.
Тесты покрывают появление новых чатов, восстановление после ошибок, сохранение
ввода и прокрутки, обновление доступности отправки и отсутствие повторной отправки
после потерянного ответа backend. Сохранённые настройки обновляются отдельно
от несохранённых изменений формы.

Тесты импорта покрывают завершение на пустой странице с `cursor: null`, в том
числе после нескольких страниц, отсутствие дубликатов и новых заданий на ответ.
Проверяются отклонение чужого источника и некорректных курсоров, безопасная
диагностика формата и отдельное сообщение об ошибке истории в панели.

## Проверка на подключённом аккаунте

- Подтверждены авторизация Umnico, получение Direct и комментариев через webhook,
  отправка текста в Direct и получение исходящего события.
- Проверены импорт отсутствовавшей истории, повторный импорт без дубликатов,
  соответствие сообщений и времени, отсутствие ответов на импорт.
- После исправления обработки пустой страницы с `cursor: null` пользователь
  подтвердил успешный импорт в чате, где ранее возникал `invalid_history_response`.
- Подтверждены сопоставление исходящего события с отправкой и повтор сохранённого
  запроса без новой отправки, включая повтор после перезапуска backend.
- Ранее пользователь проверил внешний вид панели и подтвердил, что он в порядке;
  это подтверждение относится к интерфейсу до размещения подсказки и редактора внутри окна.
- Пользователь проверил работу панели после перехода на автообновление каждые
  10 секунд и удаления кнопки «Обновить данные»; работа подтверждена.

Эти проверки закрывают приёмку перечисленных сценариев. Повтор без изменения
соответствующего поведения или интеграции не требуется.

## Приёмка VPS и переключение рабочего канала

По выводам команд и подтверждениям пользователя в серверном этапе 21–22 ноября:

- Развёрнуты отдельные staging и production; после обновления до одного SHA
  `3f4022c` сервисы активны, loopback `/health` отвечает `{"status":"ok"}`.
- Проверены вход в production-панель по HTTPS с Basic Auth и работа staging
  через SSH-туннель. Синтетическое сообщение staging сохранилось после перезапуска.
  Полная визуальная проверка всех состояний интерфейса этим не заявляется.
- Локальный backend остановлен, прежний активный webhook tuna отключён;
  зарегистрирован webhook `ai.exprofit.by`, подтверждено получение сообщений на VPS.
- После прямого HTTP 403 OpenRouter подключён через контейнер Xray с VLESS
  gRPC + REALITY. Через прокси получены HTTP 200 от публичного списка моделей
  и проверки ключа; пользователь подтвердил работу подсказок и автоответов в Direct.
- `nginx -t` и проверка systemd units успешны. Certbot timer активен, dry-run
  продления сертификата с `--run-deploy-hooks` завершился успешно.
- Созданы ручные копии SQLite staging и production, проверена целостность;
  отдельно для production-копии проверены восстановление во временный каталог
  и чтение сообщений. В рабочую базу копия не восстанавливалась.

Пути, версии и параметры контейнера записаны в [инструкции эксплуатации](DEPLOYMENT.md).
Автоматические и внешние бэкапы не настроены. Перезагрузка VPS, реальное падение
сервисов и практический откат релиза в этом этапе не проверялись.

## Границы готовности

22 ноября оба окружения обновлены с `3f4022c` до `7179303` без миграции базы.
После выполнения пользователем скрипта через sudo независимо проверены ссылки
релизов, четыре активных сервиса без перезапусков, backend и Streamlit health,
HTTPS Basic Auth (`401`) и закрытые служебные маршруты (`404`).
Новые бэкапы и journal повторно не читались из-за отсутствия беспарольного sudo.
Визуальная приёмка и реальные отправки для этого обновления не повторялись.

Качество консультаций по ассортименту ещё нужно проверить после загрузки материалов
бизнеса. Личная отправка после комментария и контракт подписи webhook не подтверждены.
Прочтение ответа клиентом и все возможные отказы реальной сети проверками не заявляются.
Изменение аккаунта или контракта Umnico требует проверки затронутых сценариев.
Текущие риски и дальнейшие действия собраны в [дорожной карте](ROADMAP.md).
