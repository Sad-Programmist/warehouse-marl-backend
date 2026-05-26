# Backend Warehouse MARL

Backend Warehouse MARL — серверная часть веб-приложения для решения задач складской логистики с применением алгоритмов обучения с подкреплением и мультиагентных систем.

Backend отвечает за хранение данных, авторизацию, управление картами склада, экспериментами и запусками, запуск обучения, выполнение симуляции обученного запуска, сбор метрик и передачу состояния симуляции во frontend через WebSocket.

## Содержание

- [Возможности](#возможности)
- [Стек технологий](#стек-технологий)
- [Структура backend-проекта](#структура-backend-проекта)
- [Основные сущности](#основные-сущности)
- [Авторизация и доступ](#авторизация-и-доступ)
- [API](#api)
- [WebSocket](#websocket)
- [Алгоритмы обучения](#алгоритмы-обучения)

## Возможности

Backend предоставляет следующие возможности:

- регистрация и вход пользователя;
- выдача и проверка access token;
- работа в гостевом режиме;
- разграничение доступа к демонстрационным и пользовательским данным;
- создание, просмотр, изменение и удаление карт склада;
- создание, просмотр, изменение и удаление экспериментов;
- создание, просмотр и удаление запусков;
- запуск обучения для выбранного запуска;
- сохранение метрик обучения;
- сохранение контрольных точек моделей;
- запуск симуляции завершенного запуска;
- пошаговое выполнение симуляции;
- воспроизведение, пауза и остановка симуляции;
- сбор метрик симуляции;
- передача состояния симуляции через WebSocket;
- сравнение нескольких завершенных запусков;
- удаление пользовательских данных.

## Стек технологий

- Python;
- FastAPI;
- SQLAlchemy;
- Pydantic;
- JWT;
- WebSocket;
- PyTorch;
- SQLite или другая СУБД, указанная в `DATABASE_URL`.

## Структура backend-проекта

Примерная структура backend-части:

```text
backend/
├── app/
│   ├── algorithms/
│   │   ├── hybrid/
│   │   ├── idqn/
│   │   ├── mappo/
│   │   └── qmix/
│   │
│   ├── api/
│   │   ├── account.py
│   │   ├── auth.py
│   │   ├── deps.py
│   │   ├── experiments.py
│   │   ├── maps.py
│   │   ├── runs.py
│   │   ├── simulation.py
│   │   └── training.py
│   │
│   ├── core/
│   │   ├── config.py
│   │   └── security.py
│   │
│   ├── db/
│   │   ├── init_db.py
│   │   └── session.py
│   │
│   ├── models/
│   │   ├── experiment.py
│   │   ├── run.py
│   │   ├── run_metric.py
│   │   ├── user.py
│   │   └── warehouse_map.py
│   │
│   ├── schemas/
│   │   ├── experiment.py
│   │   ├── pagination.py
│   │   ├── run.py
│   │   ├── run_metrics.py
│   │   ├── simulation.py
│   │   ├── simulation_metrics.py
│   │   ├── simulation_monitoring.py
│   │   ├── user.py
│   │   └── warehouse_map.py
│   │
│   ├── services/
│   │   ├── access_control.py
│   │   ├── account_service.py
│   │   ├── comparison_service.py
│   │   ├── experiment_service.py
│   │   ├── map_service.py
│   │   ├── run_metrics_service.py
│   │   ├── run_service.py
│   │   ├── simulation_runtime.py
│   │   ├── training_runtime.py
│   │   ├── user_service.py
│   │   └── websocket_manager.py
│   │
│   ├── simulation/
│   │   ├── action_space.py
│   │   ├── collision_engine.py
│   │   ├── observation_generator.py
│   │   ├── order_dispatcher.py
│   │   ├── reward_calculator.py
│   │   ├── simulation_controller.py
│   │   ├── warehouse_env.py
│   │   └── warehouse_grid_manager.py
│   │
│   └── main.py
│
├── requirements.txt
└── README.md
```

Фактическая структура может немного отличаться, но основное разделение такое:

- `api/` — HTTP и WebSocket endpoints;
- `core/` — настройки и безопасность;
- `db/` — подключение к базе и инициализация данных;
- `models/` — SQLAlchemy-модели;
- `schemas/` — Pydantic-схемы;
- `services/` — бизнес-логика;
- `simulation/` — складская среда и логика симуляции;
- `algorithms/` — реализации алгоритмов обучения.

## Основные сущности

### Пользователь

Пользователь может работать в системе после регистрации и входа. Для авторизации используется access token.

Пользовательские данные отделены от демонстрационных данных.

### Карта склада

Карта описывает складскую среду:

- размеры;
- стеллажи;
- препятствия;
- станции упаковки;
- стартовые позиции агентов;
- другие элементы среды.

Карта используется при создании эксперимента и запуске симуляции.

### Эксперимент

Эксперимент хранит конфигурацию обучения:

- выбранную карту;
- алгоритм обучения;
- параметры среды;
- параметры алгоритма;
- ограничения по количеству эпизодов и шагов.

Эксперимент не содержит результата обучения. Поэтому эксперимент не симулируется напрямую.

### Запуск

Запуск создается на основе эксперимента.

Запуск содержит:

- статус обучения;
- seed;
- конфигурацию обучения;
- итоговые метрики;
- путь к лучшей контрольной точке;
- историю метрик.

Симуляция доступна только для завершенного запуска.

### Метрика запуска

Метрики используются для анализа процесса обучения и сравнения запусков.

Примеры метрик:

- награда по эпизодам;
- ошибка обучения;
- количество завершенных заказов;
- количество столкновений;
- значение ε.

## Авторизация и доступ

Backend поддерживает два режима доступа.

### Гостевой режим

Гость может читать демонстрационные данные:

- демонстрационные карты;
- демонстрационные эксперименты;
- демонстрационные запуски.

Гость не может создавать, изменять или удалять объекты.

### Авторизованный пользователь

Авторизованный пользователь может:

- создавать собственные карты;
- создавать собственные эксперименты;
- создавать собственные запуски;
- запускать обучение;
- запускать симуляцию доступных завершенных запусков;
- удалять собственные данные.

Демонстрационные объекты защищены от изменения и удаления.

### Проверка пользователя

Для endpoints, где пользователь может быть как авторизованным, так и гостем, используется optional dependency:

```python
get_optional_current_user
```

Для endpoints, требующих авторизации, используется dependency текущего пользователя.

## API

### Служебные endpoints

```text
GET /
GET /health
```

### Авторизация

```text
POST /api/auth/register
POST /api/auth/login
GET  /api/auth/me
```

### Учетная запись

```text
GET    /api/account
DELETE /api/account/data
```

### Карты

```text
GET    /api/maps
POST   /api/maps
GET    /api/maps/{map_id}
PUT    /api/maps/{map_id}
DELETE /api/maps/{map_id}
```

### Эксперименты

```text
GET    /api/experiments
POST   /api/experiments
GET    /api/experiments/{experiment_id}
PUT    /api/experiments/{experiment_id}
DELETE /api/experiments/{experiment_id}
```

### Запуски

```text
GET    /api/runs
POST   /api/runs
GET    /api/runs/{run_id}
DELETE /api/runs/{run_id}
```

### Обучение

```text
POST /api/runs/{run_id}/training/start
POST /api/runs/{run_id}/training/stop
```

### Симуляция запуска

```text
POST /api/runs/{run_id}/simulation/start
POST /api/runs/{run_id}/simulation/step
POST /api/runs/{run_id}/simulation/play
POST /api/runs/{run_id}/simulation/pause
POST /api/runs/{run_id}/simulation/stop
GET  /api/runs/{run_id}/simulation/state
GET  /api/runs/{run_id}/simulation/metrics/summary
GET  /api/runs/{run_id}/simulation/metrics/timeseries
WS   /api/runs/{run_id}/simulation/ws
```

### Сравнение запусков

```text
GET /api/runs/compare
```


## WebSocket

WebSocket используется для передачи состояния симуляции во frontend.

Endpoint:

```text
/api/runs/{run_id}/simulation/ws
```

Для авторизованного пользователя token может передаваться через query-параметр:

```text
/api/runs/{run_id}/simulation/ws?token=<access_token>
```

Основные события:

### `simulation_started`

Отправляется после запуска симуляции.

```json
{
  "event": "simulation_started",
  "data": {}
}
```

### `simulation_tick`

Отправляется при обновлении состояния симуляции.

```json
{
  "event": "simulation_tick",
  "data": {}
}
```

### `metrics_update`

Отправляется при обновлении метрик симуляции.

```json
{
  "event": "metrics_update",
  "data": {}
}
```

### `simulation_status`

Отправляется при изменении статуса воспроизведения.

```json
{
  "event": "simulation_status",
  "data": {
    "is_playing": false,
    "message": "Симуляция поставлена на паузу"
  }
}
```

### `simulation_cleared`

Отправляется после остановки и очистки симуляции.

```json
{
  "event": "simulation_cleared",
  "data": {
    "message": "Симуляция очищена"
  }
}
```

## Алгоритмы обучения

Backend содержит реализации и runtime-логику для нескольких алгоритмов:

- IDQN;
- QMIX;
- MAPPO;
- HYBRID.

Для симуляции завершенного запуска используется сохраненная контрольная точка модели.

Поддерживаемые алгоритмы для симуляции по контрольной точке:

```text
idqn
qmix
mappo
hybrid
```

Если алгоритм не поддерживает симуляцию по контрольной точке, backend должен вернуть ошибку `400`.
