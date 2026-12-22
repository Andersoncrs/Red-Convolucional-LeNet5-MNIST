# Red Convolucional LeNet-5 sobre MNIST (Keras 3, XAI y TensorFlow.js)

Implementación rigurosa, reproducible e interpretable de **LeNet-5** (LeCun et al., 1998) en **Keras 3 puro**, con partición estricta sin *data leakage*, contraste arquitectónico frente a una Mini-CNN moderna (`3×3 + BatchNormalization + GAP`), auditoría completa de interpretabilidad (**XAI**) sobre `conv-1` y exportación exacta a **TensorFlow.js (`layers-model`)** para inferencia en tiempo real en el navegador.

Proyecto técnico del portafolio **[TodoEnDatos](https://www.todoendatos.com)** — Anderson Camilo Rodríguez Salvador.

---

## Resultados Verificados en el Conjunto de Prueba Oficial (`X_test`, 10,000 imágenes)

Todos los modelos se entrenaron con partición estricta **`entrenamiento (50,000) → validación estratificada (10,000) → prueba oficial intacta (10,000)`**, utilizando `SEED = 42` y `EarlyStopping(monitor="val_loss", restore_best_weights=True)`.

| Modelo | Params Totales | Params Entrenables | Val Loss | Val Acc (%) | Test Loss | Test Acc (%) | Error Test (%) | Épocas (Mejor) | Tiempo/Época (CPU) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LeNet5_Base`** (sin aumentación) | 61,706 | 61,706 | 0.0425 | 98.76% | 0.0268 | **99.10%** | 0.90% | 10 (5) | 4.50 s |
| **`LeNet5_Produccion`** (aumentación afín estilo LeCun 1998) | 61,706 | 61,706 | **0.0279** | **99.13%** | **0.0204** | **99.32%** | **0.68%** | 25 (20) | 6.82 s |
| **`Mini_CNN_3x3_GAP`** (`3×3 + BN + GAP`, −72.8% entrenables) | 16,986 | **16,794** | 0.0384 | 98.88% | 0.0353 | **98.88%** | 1.12% | 15 (14) | 22.45 s |

> **Referencia histórica (LeCun et al., 1998):** `99.05%` sin aumentación y `99.20%` con distorsiones afines artificiales. **`LeNet5_Produccion`** alcanza **`99.32%`** (**68 errores de 10,000 imágenes**) conservando un núcleo puro de inferencia de exactamente **61,706 parámetros** sin capas de aumentación.

---

## Arquitectura `LeNet5_Produccion` (61,706 Parámetros Exactos)

| Capa | Tipo | Configuración | Salida | Campo Receptivo | Parámetros | % Total |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `entrada_mnist` | `InputLayer` | Entrada `float32` en `[0, 255]` | `(28, 28, 1)` | $1\times 1$ | 0 | 0.00% |
| `normalizacion_entrada` | `Rescaling` | `scale = 1.0 / 255.0` (integrada en `.keras`; en el preprocesador web en TF.js) | `(28, 28, 1)` | $1\times 1$ | 0 | 0.00% |
| `conv-1` | `Conv2D` | 6 filtros $5\times 5$, `padding="same"` ($p=2$), `s=1`, ReLU | `(28, 28, 6)` | $5\times 5$ | 156 | 0.25% |
| `pooling-1` | `MaxPooling2D` | Ventana $2\times 2$, `s=2`, `padding="valid"` | `(14, 14, 6)` | $6\times 6$ | 0 | 0.00% |
| `conv-2` | `Conv2D` | 16 filtros $5\times 5\times 6$, `padding="valid"` ($p=0$), `s=1`, ReLU | `(10, 10, 16)` | $14\times 14$ | 2,416 | 3.92% |
| `pooling-2` | `MaxPooling2D` | Ventana $2\times 2$, `s=2`, `padding="valid"` | `(5, 5, 16)` | $16\times 16$ | 0 | 0.00% |
| `aplanado` | `Flatten` | Reindexación 3D $\to$ 1D | `(400,)` | $28\times 28$ | 0 | 0.00% |
| `FC1` | `Dense` | 120 neuronas, ReLU | `(120,)` | $28\times 28$ | 48,120 | 77.98% |
| `FC2` | `Dense` | 84 neuronas, ReLU | `(84,)` | $28\times 28$ | 10,164 | 16.47% |
| `output` | `Dense` | 10 neuronas, Softmax | `(10,)` | $28\times 28$ | 850 | 1.38% |
| **Total** | | **Convoluciones: 2,572 (4.17%) · Densas: 59,134 (95.83%)** | **10 probs.** | | **61,706** | **100.00%** |

---

## Interpretabilidad (XAI): Especialización de los 6 Filtros de `conv-1`

Mediante visualización divergente simétrica (`RdBu_r` + `CenteredNorm`), diagnóstico cuantitativo en las 10,000 imágenes de validación (`X_val`) y la **prueba empírica del círculo de calibración $360^\circ$**, los 6 filtros aprendidos permanecen 100% activos y se especializan complementariamente:

| Filtro | Sesgo ($b_m$) | $\|W\|_1$ | $\|W\|_2$ | $\sum W$ | Umbral ($-b_m/\|W\|_2$) | `% Dead ReLU (Val)` | Especialización observada ($360^\circ$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Filtro 1** | `-0.0425` | 2.459 | 0.609 | `+1.759` | `+0.0698` | 63.69% | Acumulador de masa / grosor de trazo |
| **Filtro 2** | `+0.0071` | 4.155 | 1.013 | `-0.645` | `-0.0070` | 23.81% | Borde vertical derecho |
| **Filtro 3** | `-0.0014` | 4.826 | 1.124 | `-0.663` | `+0.0012` | 86.45% | Borde diagonal inferior-izquierdo (SO) |
| **Filtro 4** | `+0.0022` | 5.152 | 1.167 | `-0.054` | `-0.0019` | 21.67% | Detector puro de borde horizontal inferior |
| **Filtro 5** | `+0.0675` | 4.609 | 1.087 | `-0.414` | `-0.0621` | 20.41% | Borde horizontal superior (complemento polar de F4, $\cos = -0.73$) |
| **Filtro 6** | `-0.0012` | 4.100 | 0.966 | `+0.228` | `+0.0012` | 76.13% | Borde diagonal superior-derecho (NE) |

---

## Estructura del Repositorio

```text
.
├── Red_Convolucional_LeNet5_MNIST.ipynb   # Cuaderno completo ejecutado con todas las gráficas y tablas embebidas
├── models/
│   └── lenet5_mnist_prod.keras            # Modelo entrenado nativo en formato Keras 3 (~286 KB)
├── requirements.txt                       # Dependencias mínimas verificadas (Python 3.12 / Keras 3)
└── README.md
```

---

## Reproducibilidad y Uso Local

Se recomienda gestionar el entorno con **`micromamba`** (o `conda`) y Python 3.12:

```bash
micromamba create -n lenet5 python=3.12 -y
micromamba activate lenet5
pip install -r requirements.txt
```

Para ejecutar el cuaderno:

```bash
jupyter lab Red_Convolucional_LeNet5_MNIST.ipynb
```

Para cargar el modelo nativo entrenado directamente en Python (espera tensores 4D `float32` de forma `(N, 28, 28, 1)` en rango `[0.0, 255.0]`):

```python
import keras
import numpy as np

modelo = keras.models.load_model("models/lenet5_mnist_prod.keras")
# Ejemplo con un lote simulado en [0, 255]
probabilidades = modelo.predict(np.zeros((1, 28, 28, 1), dtype="float32"), verbose=0)
digito_predicho = int(np.argmax(probabilidades[0]))
```

### Exportación a TensorFlow.js (`layers-model`)
La Sección 7 del cuaderno exporta automáticamente el artefacto web (`model.json`, `group1-shard1of1.bin` de exactamente **246,824 bytes** = $61{,}706 \times 4$ bytes `float32` little-endian, `metadata.json`) junto con un *fixture* de paridad numérica (`parity_fixture.json`) sobre 50 imágenes reales de `X_test`. Opcionalmente, las rutas de exportación pueden personalizarse mediante las variables de entorno `LENET_TFJS_EXPORT_DIR` y `LENET_PARITY_FIXTURE_PATH`.

---

## Referencias

- LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). *Gradient-Based Learning Applied to Document Recognition*. Proceedings of the IEEE, 86(11), 2278–2324.
- Lin, M., Chen, Q., & Yan, S. (2013). *Network In Network* (`arXiv:1312.4400`).
- Zeiler, M. D., & Fergus, R. (2013). *Visualizing and Understanding Convolutional Networks* (`arXiv:1311.2901`).
- Simonyan, K., & Zisserman, A. (2014). *Very Deep Convolutional Networks for Large-Scale Image Recognition* (`arXiv:1409.1556`).
- Ioffe, S., & Szegedy, C. (2015). *Batch Normalization* (`arXiv:1502.03167`).
- Lu, L. et al. (2019). *Dying ReLU and Initialization* (`arXiv:1903.06733`).
