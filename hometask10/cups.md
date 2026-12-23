---
jupyter:
  kernelspec:
    display_name: Python 3 (ipykernel)
    language: python
    name: python3
  language_info:
    codemirror_mode:
      name: ipython
      version: 3
    file_extension: .py
    mimetype: text/x-python
    name: python
    nbconvert_exporter: python
    pygments_lexer: ipython3
    version: 3.14.0
  nbformat: 4
  nbformat_minor: 5
---

::: {#2f12b359-4669-4b14-b53b-0858758b6224 .cell .code execution_count="1"}
``` python
import math
```
:::

::: {#b8c97d8d-cd57-4087-9349-a1ef3f870bb4 .cell .code execution_count="2"}
``` python
pisos = [10, 100, 100, 1000, 1000]
tazas = [2, 2, 3, 3, 5]
```
:::

::: {#e5765cbc-c4de-4033-b44c-dfb02ee1bad9 .cell .code execution_count="3"}
``` python
def comprobando_los_pisos(k, tazas):
    if tazas == 2:
        return k + (k * (k-1)) // 2

    elif tazas == 3:
        return k + (k * (k-1)) // 2 + (k * (k-1) * (k-2)) // 6

    elif tazas == 5:
        return k + (k * (k-1)) // 2 + (k * (k-1) * (k-2)) // 6 + (k * (k - 1) * (k - 2) * (k - 3)) // 24 + (k * (k - 1) * (k - 2) * (k - 3) * (k - 4)) // 120
    
    else:
        return None
```
:::

::: {#e2945405-815d-41a8-b6b1-a9a8474d5d2d .cell .code execution_count="4"}
``` python
def construir_escalera(pisos_max, k):
    pasos = []
    actual = 0
    paso = k

    while actual < pisos_max and paso > 0:
        actual += paso
        pasos.append(min(actual, pisos_max))
        paso -= 1

    return pasos
```
:::

::: {#b7db4554-3bd2-4d20-a8bc-975f04a3ed96 .cell .code execution_count="10"}
``` python
print("+------------+------------+------------------+-------------------------------------------+")
print("| Поверхи    | Стакани    | Спроби (k)       | Кроки                                     |")
print("+------------+------------+------------------+-------------------------------------------+")

for i in range(len(pisos)):

    p = pisos[i]
    t = tazas[i]

    k = 1
    while comprobando_los_pisos(k, t) < p:
        k += 1

    if t == 2:
        pasos = construir_escalera(p, k)
        estrategia = ", ".join(map(str, pasos))
    else:
        estrategia = "no lineal"
    
    print(f"| {p:<10} | {t:<10} | {k:<16} | {estrategia:<41} |")

print("+------------+------------+------------------+-------------------------------------------+")
```

::: {.output .stream .stdout}
    +------------+------------+------------------+-------------------------------------------+
    | Поверхи    | Стакани    | Спроби (k)       | Кроки                                     |
    +------------+------------+------------------+-------------------------------------------+
    | 10         | 2          | 4                | 4, 7, 9, 10                               |
    | 100        | 2          | 14               | 14, 27, 39, 50, 60, 69, 77, 84, 90, 95, 99, 100 |
    | 100        | 3          | 9                | no lineal                                 |
    | 1000       | 3          | 19               | no lineal                                 |
    | 1000       | 5          | 11               | no lineal                                 |
    +------------+------------+------------------+-------------------------------------------+
:::
:::
