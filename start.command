#!/bin/bash
set -e
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  printf 'Сначала установите зависимости по инструкции README.md.\n'
  read -r -p 'Нажмите Enter, чтобы закрыть окно.'
  exit 1
fi
exec .venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
