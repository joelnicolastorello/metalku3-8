# metalku3-8: adaptación de metalku4 a Qwen3.8-Flash-Next

Pesos: `mlx-community/Qwen3.8-Flash-Next-4bit` (111,5 GB, 22 partes), revisión `07b5dc6c54600a359b87f1e53e7adf6351c72a2c`, en `~/models/Qwen3.8-Flash-Next-4bit`. Descarga con `bajar-pesos.sh` (reanudable, log en `bajada.log`, marca `.listo` al terminar).
Referencia de comportamiento: `mlx_vlm/models/qwen4_exp/language.py` (mlx-vlm 0.8.4); es la misma arquitectura que Qwen4-35B-A3B, solo cambian las dimensiones y la cuantización.

La Mac es una Air sin ventilador: compilar con `nice`, sin pruebas ni mediciones largas.

## Diferencias frente a Qwen4-35B-A3B

| Campo | Qwen4-35B | 3.8-Flash-Next |
|---|---|---|
| model_type | qwen4_moe_text | qwen4_exp_text |
| hidden_size | 2048 | 2560 |
| capas | 40 | 48 |
| cabezas de atención | 16 | 24 |
| cabezas de valor lineales | 32 | 48 (razón 3 con 16 de clave) |
| expertos / por token | 256 / 8 | 512 / 10 |
| moe_intermediate_size | 512 | 640 |
| hc_lowrank | 256 | 320 |
| ple_embed_dim | 2048 | 2560 |
| grupo de cuantización | 64 | 32 |
| router (`mlp.gate`) | BF16 | 8 bits, grupo 64 |
| `shared_expert_gate` | 4 bits | 8 bits, grupo 64 |
| tablas n-grama del PLE | 16 tensores por cabeza | 128 fragmentos de filas (`shards.N`) sobre una tabla global |

## Cambios necesarios

1. `Qwen4SupportedShape`: aceptar el perfil nuevo (validación por perfil, no un único conjunto de valores).
2. GEMV q4 (`qwen4_hyper.metal`, `Qwen4GemvKernel`): tamaño de grupo como parámetro (`column / group`); quitar la exigencia de columnas múltiplo de 1024 (2560 = 2,5 × 1024; el bucle ya limita por carril).
3. MoE (`qwen4_moe.metal`, `Qwen4MoeKernels`, `Qwen4ExpertTable`): grupo 32; cola para `intermediate = 640` (no es múltiplo de 256); compuerta compartida de 8 bits.
4. Router: núcleo de logits con pesos de 8 bits (grupo 64); top-k con 512 expertos (hoy un experto por hilo, máximo 256) y 10 ganadores.
5. DeltaNet: razón valor/clave 3 (ya es `value_heads / key_heads`, revisar buffers) y 10.240 canales de convolución.
6. Hiperconexión: `threadgroup float lowrank[256]` pasa a 320.
7. PLE: `Qwen4PLEWeights` y el hasher con tabla global (desplazamiento por cabeza + fragmento = bisección sobre tamaños base/resto, 128 fragmentos), grupo 32, `embed_dim / cabezas = 160`.
8. Runner: `writeEmbedding` y los dequant en CPU con grupo 32; caché de expertos con ranuras de ~2,7 MB (2.048 ranuras ≈ 5,5 GB; ajustar a la RAM).
9. Pruebas: perfiles nuevos, tensores del índice (3.767), núcleos contra la CPU con pesos reales de la capa 0.
10. Renombrar el paquete y el CLAUDE.md a metalku3-8.

## Validación

No hay referencia en GPU confiable (ver metalku4): comparar capa a capa contra una referencia en CPU (mlx-vlm en CPU, o los núcleos en Swift/CPU) con los pesos reales. Una sola corrida corta de texto al final.
