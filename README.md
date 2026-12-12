Установите 64-разрядный Python 3.11 для Windows и откройте PowerShell в папке с solve.py.

Распакуйте архив из условия задачи. Положите train.csv, val.csv и test.csv рядом с solve.py.

Установите зависимости.

py -3.11 -m pip install -r requirements.txt

Скачайте модель. Это нужно сделать один раз.

curl.exe -fL --create-dirs -o models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/a06e946bb6b655725eafa393f4a9745d460374c9/Qwen3-4B-Instruct-2507-Q4_K_M.gguf

Запустите решение.

py -3.11 solve.py

Результат появится в файле answer.csv рядом с solve.py.
