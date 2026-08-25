# Runbook: воспроизведение и деплой

Здесь собрала всё, что нужно, чтобы поднять проект с нуля — от датасета до публичной
ссылки. Порядок разделов совпадает с порядком действий.

## 0. Окружение

```bash
conda create -n vsearch python=3.11 -y && conda activate vsearch
pip install -r requirements.txt        # Сервис (CPU)
pip install -r requirements-dev.txt    # Тесты и бенчмарки
```

Для обучения нужен GPU и CUDA-сборка torch; `requirements.txt` намеренно пинит
CPU-колёса, потому что сервис разворачивается на CPU-хостинге.

## 1. Датасет

Проект использует Stanford Online Products (60 502 изображения, 11 316 товаров,
12 super-категорий). Скачивается со страницы проекта Stanford:
<https://cvgl.stanford.edu/projects/lifted_struct/>

Архив распаковать так, чтобы получилось `data/Stanford_Online_Products/` с файлами
`Ebay_train.txt`, `Ebay_test.txt` и папками категорий. Все скрипты ожидают датасет
именно по этому пути (аргумент `--root`).

Датасет нужен только для обучения, оценки и сборки галереи. Для запуска готового
демо достаточно чекпойнта и папки `demo_assets/`.

## 2. Обучение

```bash
python -m src.train_arcface \
  --backbone convnext_small --pooling avg --cat-weight 1.0 --seed 42
```

Чекпойнт сохраняется как `ckpt_{backbone}_{pooling}_mtl{cat_weight}_s{seed}.pth`.
Итоговая модель проекта обучена с этими параметрами; в демо она используется под
именем `ckpt_convnext_small_avg_mtl1.0.pth`.

Ablation по архитектуре — тем же скриптом с другими значениями `--backbone`
(`resnet50`, `vit_base_patch16_224`) и `--pooling` (`avg`, `gem`). Оценка по трём
сидам — прогон с `--seed 42/43/44`.

## 3. Оценка

```bash
python -m src.eval --ckpt ckpt_convnext_small_avg_mtl1.0.pth --backbone convnext_small
python -m src.ood_bench --ckpt ckpt_convnext_small_avg_mtl1.0.pth
python -m src.cat_purity --ckpt ckpt_convnext_small_avg_mtl1.0.pth
python -m src.bench_index --art-dir artifacts --split test
```

`bench_index` считает recall и latency для точного перебора (Flat), IVF при разных
`nprobe` и HNSW при разных `efSearch` — то есть цену приближённого поиска.

## 4. Калибровка OOD-гейта

```bash
python -m src.ood_calibrate --ckpt ckpt_convnext_small_avg_mtl1.0.pth
```

На выходе `calibration.json` с параметрами Platt-масштабирования. Категории, которые
считаются вне каталога, задаются через `--ood-cats` (по умолчанию stapler, toaster,
kettle).

Важно: калибровка привязана к соотношению ID/OOD в бенчмарке. При переносе на другой
трафик её нужно пересчитывать — подробности в разделе limitations основного README.

## 5. Сборка артефактов демо

```bash
python -m src.dump_embeddings --ckpt ckpt_convnext_small_avg_mtl1.0.pth --split test
python -m src.dump_clip --split test
python -m src.prepare_gallery --n-gallery 6000 --thumb 224 --quality 85
```

Первые два скрипта пишут эмбеддинги в `artifacts/`, третий отбирает галерею из 6000
позиций, строит HNSW-индекс и режет миниатюры в `demo_assets/`. Именно `demo_assets/`
нужен сервису в рантайме; `artifacts/` нужен только для бенчмарков и оценки.

## 6. Локальный запуск

```bash
python app.py                 # http://127.0.0.1:7860
GRADIO_SHARE=1 python app.py  # Плюс временная публичная ссылка
```

Публичная ссылка поднимается только при `GRADIO_SHARE=1` — переменная сделана явной,
чтобы туннель не открывался случайно при обычном локальном запуске. Ссылка живёт
ограниченное время и годится для показа работы, но не как постоянный адрес в резюме.

При первом запуске Ultralytics докачивает веса детектора `yolo11n.pt` — нужен доступ
в интернет.

## 7. Деплой на Hugging Face Spaces

Важно на момент написания: Spaces с Gradio SDK перешли на платный тариф, бесплатны
только статические Spaces. То есть постоянная публичная ссылка требует подписки PRO.
До неё рабочий вариант — временная ссылка из раздела 6.

Шаги, когда тариф оплачен:

1. Создать Space: SDK Gradio, hardware CPU basic.
2. Frontmatter в начале `README.md` уже содержит нужные поля (`title`, `sdk`,
   `sdk_version`, `app_file`) — HF читает его как конфигурацию Space.
3. Подключить Space как второй remote и включить LFS для крупных файлов:

```bash
git remote add space https://huggingface.co/spaces/<user>/<space-name>
git lfs install
git lfs track "*.pth" "demo_assets/**"
```

4. Артефакты (`demo_assets/`, чекпойнт) в основном репозитории игнорируются, поэтому
   для Space их нужно добавить принудительно:

```bash
git add -f demo_assets ckpt_convnext_small_avg_mtl1.0.pth .gitattributes
git commit -m "chore: demo assets for HF Space"
git push space main
```

5. Держать это отдельной веткой для Space, чтобы бинарники не попадали в основную
   историю GitHub.

Ориентир по объёму: чекпойнт около 190 МБ плюс галерея с миниатюрами. Сборка Space
занимает несколько минут, логи видны во вкладке Logs.

## 8. Подводные камни, на которые я наступала

- **Нет чекпойнта в рабочей директории** — `app.py` падает на импорте, потому что
  модель грузится на уровне модуля. Проверить наличие файла перед запуском.
- **Пустой `demo_assets/`** — сервис поднимется, но галерея будет пустой; сначала
  выполнить раздел 5.
- **Устаревшая `sdk_version`** в frontmatter приводит к тому, что Space собирается со
  старым Gradio и падает на несовместимом API. Версию держать синхронной с
  `requirements.txt`.
- **LFS-квота GitHub** — 1 ГБ на бесплатном тарифе. Бинарники в основном репозитории
  не хранятся именно поэтому.
