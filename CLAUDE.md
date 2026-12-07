# metalku4 (carpeta qwen4-fieldfare)

Publicado como metalku4. Fork de QwenFieldfare para correr Qwen4-35B-A3B (texto, MLX 4 bits) con Swift y Metal. Plan,
fases y diferencias con Qwen 3.6 en `plan.md`. Lo propio del motor de origen está en `AGENTS.md`.

## Excepción declarada al estándar (pedido del usuario, 2026-12-07)

El código sigue el estilo de QwenFieldfare para no reescribir el fork: nombres en inglés,
los targets que ya tiene (`QwenFieldfareCore`, `QwenFieldfarePresentation`, la app, `Bench` y
`Pack`), pruebas con swift-testing en `Tests/` y los errores como `enum` con `LocalizedError`.
No se reorganiza en las capas de `estandar-clean` ni se traducen nombres.

Sigue rigiendo:

- Sin comentarios en el código nuevo (regla global del usuario). El código heredado del fork
  conserva los suyos.
- Lo más nuevo, nada legado ni deprecado (regla del usuario, confirmada el 2026-12-07 para este
  proyecto). El código nuevo usa Metal 4 (`MTL4CommandQueue`, `MTL4CommandBuffer`, tablas de
  argumentos y conjuntos de residencia), Swift 6 con concurrencia estricta, `@Observable` y
  swift-testing. Lo heredado que no cumple se migra en F3: la API clásica de Metal con
  `waitUntilCompleted` en cada capa, 19 `@unchecked Sendable` y 4 `nonisolated(unsafe)`.
- Accesibilidad con VoiceOver en toda vista que se toque.
- Las pruebas corren con `Scripts/test.sh`; nada se cierra con pruebas en rojo.
- Limpieza al terminar de compilar: `swift package clean`, borrar `.build/` y detener los
  `swift-build` colgados.

## Remotos y ramas

- `origin`: github.com/joelnicolastorello/metalku4 (público, fork de github del upstream).
  La rama local `qwen4` se sube a `main` de origin (`git push origin qwen4:main`).
- `upstream`: github.com/tanishqpatil/qwen-fieldfare. No se empuja ahí.
- Autoría de los commits: nombre y correo no-reply de github fijados en la configuración local
  del repositorio.
- La atribución a QwenFieldfare y TurboFieldfare (licencia Apache 2.0) está en `README.md`,
  `NOTICE` y `CITATION.cff`; no se quita. Al autor se le avisó por cortesía en
  github.com/tanishqpatil/qwen-fieldfare/issues/1 (2026-12-07).

## Modelo

- Pesos: `mlx-community/Qwen4-35B-A3B-4bit-text` en `~/models/Qwen4-35B-A3B-4bit-text` (31,3 GB).
  Nunca se suben ni se copian al repositorio.
- Un solo proceso que cargue el modelo a la vez.

## Estado

- 2026-12-07: F0 hecha, sin commitear. Fork creado y plan escrito. En `Sources/QwenFieldfareCore/Qwen4/`:
  configuración validada contra lo soportado, hash de n-gramas (coincide con la referencia de
  Python en tamaños, multiplicadores y filas, incluso pasando un EOS) y mapa de tensores (coincide
  exacto con los 2.271 del índice publicado). 14 pruebas nuevas; la batería completa pasa (46 y 17).
  Descarga de pesos en curso a `~/models/Qwen4-35B-A3B-4bit-text`, revisión
  `a273992c21ffb7ce7fdfd67c360a6497d5bb364f`.
- 2026-12-07: F1 empezada directo en Metal 4. `Qwen4/Metal/Qwen4MetalContext.swift` (cola
  `MTL4CommandQueue`, `MTL4Compiler` que compila `Metal/Qwen4/*.metal` en tiempo de ejecución,
  conjunto de residencia, tablas de argumentos) y `Qwen4HyperConnectionKernels.swift` (tres
  núcleos fusionados, parámetros en un buffer constante, barreras explícitas entre despachos).
  2 pruebas comparan la GPU con una referencia en CPU con forma real (2.048 × 4, rango 256);
  la batería completa pasa (48 pruebas). Sin `@unchecked Sendable`: los tipos con buffers no son
  `Sendable` y los va a poseer el actor del runner.
- 2026-12-07: pesos bajados y verificados con las sha256 publicadas. `Qwen4SafetensorsArchive`
  mapea los 7 archivos con `mmap` y entrega tensores como buffers sin copia (`bytesNoCopy`) que
  entran al conjunto de residencia. Router en `Metal/Qwen4/qwen4_router.metal` (logits BF16 en
  fp32, top-8 y softmax de los 8). Las pruebas con pesos reales (`Qwen4CheckpointKernelTests`,
  conexión hiper y router de la capa 0) corren solo si el modelo está en `~/models`; la batería
  completa pasa (51 y 17).
- 2026-12-07: MoE en `Metal/Qwen4/qwen4_moe.metal`: dos despachos para los 8 expertos ruteados
  más el compartido y su compuerta. Las direcciones de cada experto van en una tabla de punteros
  de GPU (`Qwen4ExpertTable`) que escribe la CPU, así el mismo núcleo lee de ranuras del caché o
  directo del checkpoint. Probado contra la CPU con ranuras al azar y con los expertos reales
  de la capa 0.
- 2026-12-07: DeltaNet en `Metal/Qwen4/qwen4_deltanet.metal` (paso de convolución con estado de
  3 y recurrencia fusionada con normalización y compuerta `sigmoid`) y `Qwen4GemvKernel` para las
  proyecciones de 4 bits. Coincide con la CPU en dos tokens seguidos con los pesos reales de la
  capa 0, incluidos ambos estados. La batería completa pasa (54 y 17).
- 2026-12-07: primer texto. Atención (`qwen4_attention.metal`, compuerta de salida y RoPE parcial,
  probada con la capa 3 real), PLE de la capa 1 (`qwen4_ple.metal`, sin prueba propia todavía),
  caché de expertos LRU que se llena con `pread` en paralelo (`Qwen4ExpertCache`, 1.024 ranuras,
  1,8 GB), `Qwen4Runner` (síncrono: espera a la GPU en cada capa para leer el router) y el
  ejecutable `Qwen4Generate` (`swift build -c release --product Qwen4Generate`, luego
  `.build/release/Qwen4Generate "pregunta" tokens`). Responde bien preguntas cortas; decodifica a
  11-18 tok/s con 2,2 GB de huella. Contexto hasta 4.096 con atención completa: pasando 2.048 es
  una aproximación porque el indexador disperso no está hecho.
- 2026-12-07: validado de punta a punta contra mlx-lm en CPU (`qwen4_referencia_cpu.py`, en el
  scratchpad de la sesión): error por capa de 1e-6 y el mismo argmax en todos los tokens. La
  referencia de MLX en GPU es menos precisa que el runner (5e-4 contra 4e-5 en float64), así que
  se compara contra la CPU. Los 7 tests fallidos de la tarea larga son del modelo, no del runner.
- 2026-12-07: optimización. GEMV de 4 bits con cargas `uint4`, 4 filas por simdgroup y reparto
  de columnas entre simdgroups en matrices bajas; paso de DeltaNet con un simdgroup por fila del
  estado (lectura contigua, una pasada). Los pesos densos se copian alineados al cargar (los
  offsets de safetensors no garantizan alineación para cargas anchas). Caché de expertos por
  defecto de 2.048 ranuras: 17,5 tok/s con 5,2 GB de huella (1.024: 14,5 tok/s y 3,3 GB) en un
  M5 de 16 GB. Probado y descartado: precarga especulativa de expertos de la capa siguiente
  (acierta el 55 % y la lectura en paralelo frena la GPU) y `F_NOCACHE` (la caché de archivos de
  macOS sirve de segunda caché de expertos). La espera ida y vuelta CPU-GPU es de 23 µs; lo que
  queda es lectura del SSD (unos 5 GB/s) y la GPU trabajando a ráfagas con el reloj bajo.
- Próximo: expertos empaquetados en un archivo propio (una lectura de 1,77 MB por experto; ocupa
  18 GB más de disco), prefill por lotes, indexador disperso, muestreo con temperatura y la app.
