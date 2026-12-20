# ДЗ 3. Вызовы инструментов с LoRA

**Уденеев Александр Владимирович, М05-602**

[Отчёт](report.md) · [Сравнение вариантов](experiments.csv) · [Графики](learning.png) · [Адаптер LoRA](https://github.com/Demoren1/giraf_hw3/releases/download/v1.0/final.zip)

Итоговый адаптер верно обработал 233 из 300 запросов dev (77,67%). На тесте в 495 из 500 строк получен список вызовов нужного формата. Эталоны теста закрыты.

## Подготовка

Команды выполняются из корня работы в отдельном окружении Python 3.12. На Colab выберите ускоритель T4. Если меняли уже импортированные пакеты, перезапустите ядро.

```bash
python -m pip install -r requirements.txt
python download.py
```

Скрипт загружает только три файла из [репозитория курса](https://github.com/Dustin-RS/LLM_MIPT/tree/1347d27bbeef34551cee8e9ac4983541487af2f4/homeworks) и сверяет их с Git. Версия [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) зафиксирована в `runtime.py`. Путь к локальной копии можно задать переменной `QWEN_PATH`. Устройство выбирается между CUDA и MPS.

На T4 команды запускаются как написано ниже. Для ускорения генерации на Apple Silicon к командам `predict.py` можно добавить `--engine mlx --batch-size 64`. В обоих случаях веса и адаптер загружаются через Transformers и PEFT. Для MLX объединённые веса переносятся в память без дополнительной квантизации.

## Генерация с готовым адаптером

После подготовки окружения можно сразу получить ответы. Архив содержит каталог `adapters/final`.

```bash
curl -fL https://github.com/Demoren1/giraf_hw3/releases/download/v1.0/final.zip -o final.zip
python -m zipfile -e final.zip .
python predict.py --adapter adapters/final --input data/test_inputs.jsonl --output test_answers.jsonl
```

Для [базовых ответов](test_answers_base.jsonl) и [ответов с LoRA](test_answers.jsonl) использован MLX с батчем 64. Из-за округления при вычислениях на разных устройствах отдельные ответы могут отличаться.

В описаниях инструментов встречаются значения по умолчанию, похожие на ключи API. При сохранении `predict.py` маскирует длинные значения полей API-ключей и секретов строкой `[REDACTED]`, сохраняя заглушки вида `your_...`. Это затронуло одну строку тестового файла базы. Ответы итогового адаптера и оценки на dev остались без изменений. Сырые генерации сохраняются только локально в `runs/`.

## Базовая модель

```bash
python predict.py --adapter none --input data/dev.jsonl --output results/dev_base.jsonl
python predict.py --adapter none --shots 3 --input data/dev.jsonl --output results/dev_three_shot.jsonl
python predict.py --adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl
```

Для дополнительного сравнения движков на Mac после первой команды запустите `python predict.py --adapter none --input data/dev.jsonl --output results/dev_base_mlx.jsonl --engine mlx --batch-size 64`. Сохранены [предсказания Transformers](results/dev_base.jsonl) и [предсказания MLX](results/dev_base_mlx.jsonl).

## Сравнение адаптеров

```bash
for variant in attention8 lora8 lora16 qlora8
do
    python train.py --variant "$variant" --examples 256
    python predict.py --adapter "adapters/$variant" --input data/dev.jsonl --output "results/dev_$variant.jsonl"
done
python analyze.py --comparison
```

Во всех четырёх запусках совпадают 256 примеров, порядок батчей и 32 шага. Для QLoRA скрипт `nf4.py` хранит два четырёхбитных индекса в байте. При оценке каждый адаптер объединяется с исходной моделью в FP16.

## Итоговый запуск

```bash
python train.py --name final --variant lora8 --examples 1024
python predict.py --adapter adapters/final --input data/dev.jsonl --output results/dev_final.jsonl
python score.py --pred results/dev_final.jsonl --ref data/dev.jsonl --errors runs/errors.jsonl
python predict.py --adapter adapters/final --input data/test_inputs.jsonl --output test_answers.jsonl
python analyze.py
```

Аргумент `--adapter` принимает локальный путь, идентификатор на Hugging Face или `none`. Для продолжения прерванной генерации повторите ту же команду с `--resume`. Если памяти мало, уменьшите `--batch-size` при генерации или укажите `--micro-batch 1` при обучении. Эффективный батч останется равен 8.

Скрипт `analyze.py` читает ответы на dev и журналы в `results/`, формирует `experiments.csv`, `learning.png` и [подробную сводку](results/metrics.json). Для их пересчёта по готовым предсказаниям после установки зависимостей достаточно команд `python download.py` и `python analyze.py`. В таблице точность дана долей. Для базовой модели столбец пиковой памяти обучения пуст.

Исходные данные взяты из [Salesforce/xlam-function-calling-60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k), CC BY 4.0, в разбиении [ДЗ 3](https://github.com/Dustin-RS/LLM_MIPT/tree/mipt_26f/homeworks/hw03_lora_tools). Материалы курса и базовые веса исключены из Git, кроме официального `score.py`.
