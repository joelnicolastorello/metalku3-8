#!/bin/zsh
R=07b5dc6c54600a359b87f1e53e7adf6351c72a2c
D=$HOME/models/Qwen3.8-Flash-Next-4bit
cd "$D" || exit 1
files=(config.json generation_config.json chat_template.jinja tokenizer.json tokenizer_config.json vocab.json preprocessor_config.json processor_config.json video_preprocessor_config.json model.safetensors.index.json)
for i in $(seq -w 1 22); do files+=(model-000$i-of-00022.safetensors); done
for f in $files; do
  until curl -fL -C - --retry 5 -o "$f" "https://huggingface.co/mlx-community/Qwen3.8-Flash-Next-4bit/resolve/$R/$f"; do sleep 5; done
done
echo LISTO > "$D/.listo"
