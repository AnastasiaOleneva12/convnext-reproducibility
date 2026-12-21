# Продолжение экспериментов CIFAR-100: ResNet + EMA

Этот архив **дополняет**, а не заменяет `convnext_protocol_tools.zip`.

## Что внутри
- `prepare_resnet.py`: по фактическому числу параметров Proposed Tiny подбирает CIFAR-ResNet-18 с отклонением не более 5%, добавляет `models/matched_resnet.py` в отдельную копию авторского репозитория.
- `matched_resnet.py`: ResNet-18 (2 BasicBlock на стадию), stem 3×3 stride 1 без maxpool, настраиваемые ширины; распределённый DropPath с общей конечной величиной 0.1, как в Proposed Tiny.
- `run_resnet.py`: отдельный Python-процесс с W&B, 75 эпох, 3 seed, те же train/validation indices и основной train loop; auto-resume и раздельные папки на Google Drive.
- `diagnose_ema.py`: сравнение обычных весов, исходных EMA-весов, EMA со статистиками BN от обычной модели и EMA после пересчёта статистик на TRAIN; оценивает только VALIDATION.

## Ожидаемая структура Google Drive
`/content/drive/MyDrive/convnext_repro/convnext_protocol_tools/` — старые скрипты, уже загруженные ранее.
`/content/drive/MyDrive/convnext_repro/convnext_baseline_tools/` — новые скрипты из этого архива.
`/content/drive/MyDrive/convnext_repro/splits/cifar100_45k_5k_seed2026.npz` — исходный общий split.

Загрузите `convnext_resnet_ema_tools.zip` в один Colab, распакуйте в `convnext_repro/`, затем используйте предоставленные `03_resnet_colab.ipynb` и `05_ema_diagnostics_colab.ipynb`. Блокноты самостоятельно клонируют авторский код в свои независимые `/content` среды.

## Важные ограничения
- ResNet-18 **адаптирована по ширине и stem** под CIFAR-100 и целевой размер Proposed Tiny. Она **не** совпадает с обычной ImageNet ResNet-18 по размеру/первой свёртке. Конкретные ширины и числа параметров записываются в `resnet_match.json`.
- Изменения в коде `main.py` и `models/matched_resnet.py` сохраняются в файлах результатов вместе с версиями библиотек и Git commit. Ширина подбирается **до** основных тренировок.
- Настройки оптимизации, split и train loop сохранены из существующего протокола. Однако даже совпадающее число параметров **не гарантирует равную вычислительную стоимость**.
- Диагностика EMA использует весовую пару из **одной и той же последней эпохи** (`checkpoint-74.pth`). Статистики BatchNorm пересчитываются на TRAIN без mixup/других augmentation, на VALIDATION только оценивается. Она не переписывает чекпойнты.
- Для тестирования использовать `--epochs 2 --warmup 1`, а реальные основные эксперименты всегда запускать с `--epochs 75 --warmup 5` **с нуля**.
