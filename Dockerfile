FROM python:3.12-slim

WORKDIR /app

# Только код, шаблоны и статика — ключи и база в образ не попадают
COPY app.py classifier.py settings.py ./
COPY templates/ templates/
COPY static/ static/

# В контейнере сервер обязан слушать все интерфейсы
ENV HOST=0.0.0.0
ENV PORT=8000

# Без ключа API сервис полноценно работает в демо-режиме:
# заявки сохраняются, классификатор возвращает фиксированный ответ
ENV MODEL_MODE=demo
ENV DEMO_MODEL_REPLY=ok

EXPOSE 8000

CMD ["python", "app.py", "--host", "0.0.0.0", "--port", "8000"]
