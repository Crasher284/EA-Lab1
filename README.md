# Lab1 — комплект сдаваемых материалов

## Состав

- `Lab1.py` — исходная программа: генетический алгоритм, random search и визуализация 2D.
- `experiments.txt` — команды всех 16 серий запусков, включая увеличенный бюджет 50 000.
- `experiments.csv` — машиночитаемая таблица параметров и статуса журналов.
- `results.csv` — конечные результаты 20 попыток для каждой из 14 серий, журналы которых импортированы в рабочую область (280 строк данных).
- `requirements.txt` — зависимости Python.
- `Lab1Report.md` — краткий отчёт в Markdown (копия отчёта Notion).
- `logs/` — журналы запусков и графики сходимости.

## Установка

Требуется Python 3.12 или новее. Версия 3.12 нужна для синтаксиса f-строк с повторным использованием кавычек, который присутствует в двух строках сохранения графика в исходном коде.

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
New-Item -ItemType Directory -Force logs
```

macOS / Linux:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p logs
```

## Запуск

Базовая команда GA из `experiments.txt`:

```bash
python Lab1.py ga --budget 10000 --tries 20 --seed 42 --progress_every 100 --log logs/ga_baseline.log
```

Она использует CLI-значение по умолчанию `p_min=0.0`, а также `size=100`, `alpha=0.75`, `beta_max=0.5`, `beta_min=0.01`.

Команда GA для базовой конфигурации параметрического сравнения с `p_min=0.25`:

```bash
python Lab1.py ga --budget 10000 --tries 20 --seed 42 --progress_every 100 --size 100 --p_min 0.25 --alpha 0.75 --beta_max 0.5 --beta_min 0.01 --log logs/ga_pmin025.log
```

Случайный поиск для сравнения при том же бюджете:

```bash
python Lab1.py random --limit 10000 --tries 20 --seed 42 --progress_every 100 --log logs/random_baseline.log
```

Все 16 команд, включая серии с бюджетом 50 000, находятся в `experiments.txt`.

## Выходные файлы

Параметр `--log` записывает консольный журнал в указанный файл. Дополнительно код сохраняет рядом график с именем `<имя_журнала>.png`, например `logs/ga_baseline.log.png`. Перед запуском каталог `logs` нужно создать вручную. После сохранения графика вызывается `plt.show()`.

## Примечания к экспериментам

- CLI-default для `ga --p_min` в `build_parser()` равен 0.0. Поэтому команда `ga_baseline` без флага `--p_min` соответствует `ga_pmin000`, а не серии `p_min=0.25`.
- Параметры в `experiments.csv` восстановлены непосредственно из команд `experiments.txt` с учётом значений по умолчанию из `Lab1.py`.
- Для 14 серий доступны импортированные журналы и графики; в `results.csv` включено 280 конечных значений (14 × 20 попыток).