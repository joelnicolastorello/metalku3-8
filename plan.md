# Plan: Qwen4-35B-A3B sobre QwenFieldfare

Fecha de inicio: 2026-12-07.

## Objetivo

Correr Qwen4-35B-A3B (texto) en una Mac con Apple Silicon y 16 GB de memoria, con el motor
Swift + Metal de QwenFieldfare: pesos densos residentes, expertos leídos del SSD con caché
acotada y tablas de n-gramas leídas del SSD por token. Meta inicial: salida idéntica a la
referencia en contexto de hasta 2.048 tokens.

## Base

- Fork de [QwenFieldfare](https://github.com/tanishqpatil/qwen-fieldfare) (Apache 2.0), que a su
  vez deriva de [TurboFieldfare](https://github.com/drumih/turbo-fieldfare). Remoto `upstream`,
  rama de trabajo `qwen4`.
- Referencias del modelo:
  - mlx-lm, `mlx_lm/models/qwen4_exp/` (`layers.py`, `model.py`, `checkpoint.py`): describe el
    formato exacto del checkpoint MLX que vamos a leer.
  - transformers, `src/transformers/models/qwen4_moe/modeling_qwen4_moe.py`: referencia de PyTorch.
- Pesos: `mlx-community/Qwen4-35B-A3B-4bit-text` (31,3 GB, 7 shards, afín 4 bits, grupo 64, sin
  visión ni MTP). Configuración oficial: `Qwen/Qwen4-35B-A3B`.

## Qué comparte con Qwen 3.6 (se reutiliza)

Misma configuración de base, verificada en los `config.json` de los dos modelos:

- 40 capas: 30 Gated DeltaNet y 10 de atención (una cada cuatro).
- Ancho 2.048; 256 expertos con 8 activos, intermedio 512; experto compartido de 512 con compuerta.
- Atención: 16 cabezas de consulta, 2 de clave-valor, dimensión 256, compuerta de salida en
  `q_proj`, RoPE parcial (64 de 256) con base 10.000.000.
- DeltaNet: 16 cabezas de clave y 32 de valor de 128, convolución de 4.
- Vocabulario de 248.320. Nombres de expertos `mlp.switch_mlp.{gate,up,down}_proj`.

Se reutilizan: el streaming de expertos con su caché y su almacén empaquetado, los núcleos de
DeltaNet, la atención con caché FP16, los GEMV de 4 bits, el muestreo y la app.

## Qué cambia en Qwen 4

1. **Conexiones hiper (cuatro flujos residuales).** El residuo pasa de 2.048 a 4 × 2.048 = 8.192.
   Antes de la atención y antes del MoE, `GatedResidual`: RMSNorm por grupos de 2.048 sobre los
   8.192 (`hc_norm`, peso ya sumado `1 + w` en MLX); `input_mix_weight_down` 8.192 → 260 (las
   primeras 256 salidas son el rango bajo y las últimas 4 son `block_inject`, fusionado por
   mlx-lm); `silu(x / 4)`; `input_mix_weight_up` 256 → 8.192; `sigmoid`; la entrada del bloque es
   el promedio de los 4 flujos ponderados (2.048). Después del bloque, cada flujo suma
   `salida × 2 · sigmoid(inject / 4)`. Al final, `hyper_connection_mixer` (sin inject) da los
   2.048 que van a `lm_head`.
2. **Sin `input_layernorm`, `post_attention_layernorm` ni `model.norm`.** La mezcla normaliza.
3. **Router sin cuantizar.** `mlp.gate.weight` en BF16 [256, 2.048], logits en FP32; softmax de
   los 8 mejores. `shared_expert_gate` en 4 bits (en 3.6 era 8 bits).
4. **DeltaNet con compuerta `sigmoid`** en la norma de salida (`output_gate_type`), no `silu`.
5. **PLE con n-gramas, solo en la capa índice 1** (`ple_layer_ids = [2]`, contadas desde 1):
   - 16 tablas (bigramas y trigramas, 8 cabezas cada uno) de unos 10 millones de filas por 128,
     en 4 bits: 10,24 GB en disco. Por token se leen 16 filas: se mapean del disco, no se cargan.
   - Índices por hash: multiplicadores de `splitmix64` con semilla, `xor` de token × multiplicador,
     resto por un primo por cabeza (primos sucesivos desde `ngram_vocab_size_base`). Historia de 2
     tokens; antes de un EOS todo se lee como EOS.
   - `key_proj` 2.048 → 8.192 y `value_proj` 2.048 → 2.048 (4 bits); compuerta por flujo con
     `sqrt(|g|) · signo(g)` y `sigmoid`; convolución causal por canal de 8.192, núcleo 4 y
     dilatación 3 (estado de 9 pasos), con `silu`.
6. **Atención dispersa (QSA).** Hasta 2.048 tokens de contexto es atención causal común: el
   indexador no elige nada. Desde ahí, un indexador (4 cabezas de 128 más una clave) puntúa
   bloques de 4 tokens con `relu(q·k)` sumado entre cabezas y elige 512 bloques, más el bloque
   propio incompleto. La caché guarda la clave promedio de cada bloque con RoPE de su inicio.
7. **Prefijos de tensores** `model.` y `lm_head.` (en el fork de 3.6 eran `language_model.`).

## Diseño del runner de Qwen 4 (Metal 4, rendimiento máximo)

Principio: todo lo que la GPU necesita vive en buffers. Por token, la CPU solo escribe el token y
la posición, lee del SSD los expertos que faltan y señala eventos. Nada de `waitUntilCompleted`.

- **API:** `MTL4CommandQueue` única, un `MTL4CommandAllocator` por cuadro en anillo de 3,
  `MTL4ArgumentTable` con direcciones de GPU (sin `setBytes`: los parámetros van en buffers de
  constantes armados al cargar), un `MTLResidencySet` con todo lo residente agregado a la cola
  una sola vez, pipelines con `MTL4Compiler` desde el código fuente de los `.metal`.
- **Orden explícito:** Metal 4 no rastrea dependencias. Cada despacho que lee lo que escribió el
  anterior lleva `barrierAfterEncoderStages(.dispatch, beforeEncoderStages: .dispatch)`; entre
  buffers de comandos, la cola los ordena con eventos.
- **Una sola espera por capa, la inevitable:** la CPU necesita los 8 expertos del router para
  leer del SSD los que no están en caché. Por capa:
  1. GPU, fase A: mezcla hiper, DeltaNet o atención, inyección, mezcla hiper del MoE, router
     BF16 con top-8 y softmax, y el experto compartido completo (no depende del router). Al
     terminar, la cola señala `routerListo = capa`.
  2. CPU: espera ese valor del `MTLSharedEvent` (sin dormir el hilo con esperas de buffer),
     asigna casillas, lanza en paralelo los `pread` de las faltas y, sin esperarlos, codifica y
     envía la fase B de esta capa y la fase A de la siguiente, detrás de un
     `queue.waitForEvent(expertosListos, capa)`.
  3. CPU: al terminar las lecturas, `expertosListos.signaledValue = capa`; la GPU arranca sola.
  Así la GPU no espera a que la CPU codifique y la CPU no espera a la GPU salvo por el router.
- **Precarga especulativa:** mientras la GPU corre la fase A de la capa siguiente, la CPU lee los
  expertos que esa capa usó en el token anterior (los del fork de 3.6 aciertan seguido).
- **Fusión de núcleos de las conexiones hiper** (hecho, en `Metal/Qwen4/qwen4_hyper.metal`):
  `qwen4_inject_norm` (suma del bloque anterior más RMSNorm por grupos, un despacho),
  `qwen4_q4_gemv` (GEMV de 4 bits 8.192 → 260) y `qwen4_hc_up_mix` (GEMV 256 → 8.192 con `silu`
  de entrada, `sigmoid` y promedio de los 4 flujos en el mismo núcleo, sin escribir los 8.192
  intermedios; también escribe los 4 factores de inyección).
- **Después (F3):** grabar las fases en buffers de comandos indirectos al cargar, para que cada
  token solo encole ejecuciones ya grabadas.

## Fases

- **F0. Base (en curso).** Fork, documentos, configuración de Qwen 4 validada, hash de n-gramas
  probado contra la referencia, mapa de tensores probado contra el índice real.
- **F1. Correctitud hasta 2.048 tokens.** Conexiones hiper, router BF16, compuerta 4 bits,
  compuerta `sigmoid`, PLE, mezcla final. Prefill token a token. Criterio: tokens idénticos a la
  referencia en modo voraz.
- **F2. Contexto largo.** Indexador, caché de bloques, top-k y atención sobre los elegidos.
- **F3. Velocidad y modernización.** Pasar el camino caliente a Metal 4 (colas y buffers de
  comandos reutilizables, tablas de argumentos, conjuntos de residencia) y sacar las esperas
  sincrónicas por capa; quitar los `@unchecked Sendable` y `nonisolated(unsafe)` heredados o dejar
  escrita su invariante. Fusión de núcleos, prefill por trozos, ajuste de la caché de expertos.
- **F4. App.** Plantilla de chat de Qwen 4, prueba con VoiceOver, nombre y textos.

## Riesgos

- **Oráculo en 16 GB.** mlx-lm con el modelo entero no entra en memoria. Plan: referencia en
  Python que lee capa por capa del disco (numpy sobre safetensors), o correrla en una máquina con
  más memoria.
- **Memoria.** Cálculo previo: unos 3 a 5 GB de Metal como el fork de 3.6, más los 8.192 del
  residuo y las conexiones hiper (unos 170 MB). Por medir.
- **Disco.** 31 GB del modelo más el almacén empaquetado opcional de expertos (unos 18 GB).
- **Formato.** La plantilla de chat y los tokens especiales de Qwen 4 todavía no se revisaron.

## Decisiones

- 2026-12-07: el código sigue el estilo de QwenFieldfare (inglés, su estructura de targets y sus
  pruebas con swift-testing), no el esquema de capas de la skill; ver `CLAUDE.md`.
- 2026-12-07: primero texto solo; visión y MTP quedan afuera.
- 2026-12-07: el runner de Qwen 4 se escribe directo en Metal 4 reutilizando los núcleos `.metal`;
  no se migra el runner de Qwen 3.6, que se borra cuando el de Qwen 4 lo reemplace.
