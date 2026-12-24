# Arithmetic screen for #45

Median GPU µs per dispatch. See the [definitions and limitations](products.md). Each heading links the raw samples.

## [run-products-screen-0.5-chrome](evidence/products/run-products-screen-0.5-chrome.json)

Revision `201278b7d4b244b8d8bff85ecbf23a4e6ad941e7`

| Kernel | fp32 | guarded | packed | guarded-direct | direct | short | checked-short | reduce |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| batch.qkv | 49.15 | 77.82 | 49.15 | 59.39 | 40.96 | 40.96 | 57.34 | 47.10 |
| micro | 53.25 | 57.34 | 51.20 | 53.25 | 51.20 | 51.20 | 53.25 | 49.15 |
| batch.swiglu | 81.92 | 208.90 | 94.21 | 190.46 | 75.78 | 81.92 | 122.88 | 75.78 |
| ffn_down | 143.36 | 245.76 | 155.65 | 204.80 | 139.26 | 143.36 | 172.03 | 141.31 |

| Kernel | Guard packed | Guard direct | Pack guarded | Pack plain | Interaction | Explicit FP32 − dot |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| batch.qkv | 28.67 | 18.43 | 18.43 | 8.19 | 10.24 | -2.05 |
| micro | 6.14 | 2.05 | 4.10 | 0.00 | 4.10 | -4.10 |
| batch.swiglu | 114.69 | 114.69 | 18.43 | 18.43 | 0.00 | -6.14 |
| ffn_down | 90.11 | 65.54 | 40.96 | 16.38 | 24.58 | -2.05 |

Conversion and sum without multiplication took 53.25 µs direct and 51.20 µs packed.

## [run-products-screen-0.5-dawn](evidence/products/run-products-screen-0.5-dawn.json)

Revision `201278b7d4b244b8d8bff85ecbf23a4e6ad941e7`

| Kernel | fp32 | guarded | packed | guarded-direct | direct | short | checked-short | reduce |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| batch.qkv | 49.15 | 77.82 | 45.06 | 57.34 | 40.96 | 45.06 | 57.34 | 47.10 |
| micro | 61.44 | 67.58 | 63.49 | 65.54 | 61.44 | 61.44 | 65.54 | 61.44 |
| batch.swiglu | 81.92 | 208.90 | 96.26 | 192.51 | 77.82 | 79.87 | 122.88 | 77.82 |
| ffn_down | 143.36 | 245.76 | 155.65 | 200.70 | 139.26 | 143.36 | 172.03 | 139.26 |

| Kernel | Guard packed | Guard direct | Pack guarded | Pack plain | Interaction | Explicit FP32 − dot |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| batch.qkv | 32.77 | 16.38 | 20.48 | 4.10 | 16.38 | -2.05 |
| micro | 4.10 | 4.10 | 2.05 | 2.05 | 0.00 | 0.00 |
| batch.swiglu | 112.64 | 114.69 | 16.38 | 18.43 | -2.05 | -4.10 |
| ffn_down | 90.11 | 61.44 | 45.06 | 16.38 | 28.67 | -4.10 |

Conversion and sum without multiplication took 61.44 µs direct and 61.44 µs packed.

## [run-products-screen-1.5-chrome](evidence/products/run-products-screen-1.5-chrome.json)

Revision `201278b7d4b244b8d8bff85ecbf23a4e6ad941e7`

| Kernel | fp32 | guarded | packed | guarded-direct | direct | short | checked-short | reduce |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| batch.qkv | 73.73 | 133.12 | 81.92 | 124.93 | 73.73 | 73.73 | 92.16 | 73.73 |
| micro | 43.01 | 45.06 | 43.01 | 45.06 | 40.96 | 45.06 | 45.06 | 43.01 |
| batch.swiglu | 249.86 | 684.03 | 286.72 | 643.07 | 221.18 | 233.47 | 376.83 | 223.23 |
| ffn_down | 344.06 | 516.10 | 364.54 | 417.79 | 339.97 | 344.06 | 393.22 | 339.97 |

| Kernel | Guard packed | Guard direct | Pack guarded | Pack plain | Interaction | Explicit FP32 − dot |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| batch.qkv | 51.20 | 51.20 | 8.19 | 8.19 | 0.00 | 0.00 |
| micro | 2.05 | 4.10 | 0.00 | 2.05 | -2.05 | 0.00 |
| batch.swiglu | 397.31 | 421.89 | 40.96 | 65.54 | -24.58 | -26.62 |
| ffn_down | 151.55 | 77.82 | 98.30 | 24.58 | 73.73 | -4.10 |

Conversion and sum without multiplication took 40.96 µs direct and 45.06 µs packed.

## [run-products-screen-1.5-dawn](evidence/products/run-products-screen-1.5-dawn.json)

Revision `201278b7d4b244b8d8bff85ecbf23a4e6ad941e7`

| Kernel | fp32 | guarded | packed | guarded-direct | direct | short | checked-short | reduce |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| batch.qkv | 69.63 | 124.93 | 73.73 | 114.69 | 69.63 | 67.58 | 81.92 | 69.63 |
| micro | 40.96 | 40.96 | 36.86 | 40.96 | 36.86 | 36.86 | 40.96 | 36.86 |
| batch.swiglu | 249.86 | 684.03 | 288.77 | 636.93 | 225.28 | 233.47 | 376.83 | 225.28 |
| ffn_down | 333.82 | 509.95 | 360.45 | 415.74 | 331.78 | 335.87 | 385.02 | 327.68 |

| Kernel | Guard packed | Guard direct | Pack guarded | Pack plain | Interaction | Explicit FP32 − dot |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| batch.qkv | 51.20 | 45.06 | 10.24 | 4.10 | 6.14 | 0.00 |
| micro | 4.10 | 4.10 | 0.00 | 0.00 | 0.00 | -4.10 |
| batch.swiglu | 395.26 | 411.65 | 47.10 | 63.49 | -16.38 | -24.58 |
| ffn_down | 149.50 | 83.97 | 94.21 | 28.67 | 65.54 | -6.14 |

Conversion and sum without multiplication took 38.91 µs direct and 36.86 µs packed.

## [run-products-screen-3-chrome](evidence/products/run-products-screen-3-chrome.json)

Revision `201278b7d4b244b8d8bff85ecbf23a4e6ad941e7`

| Kernel | fp32 | guarded | packed | guarded-direct | direct | short | checked-short | reduce |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| batch.qkv | 69.63 | 131.07 | 73.73 | 120.83 | 69.63 | 69.63 | 86.02 | 69.63 |
| micro | 32.77 | 36.86 | 32.77 | 36.86 | 32.77 | 32.77 | 34.82 | 32.77 |
| batch.swiglu | 356.35 | 1015.81 | 417.79 | 944.13 | 315.39 | 339.97 | 552.96 | 315.39 |
| ffn_down | 409.60 | 647.17 | 446.46 | 569.34 | 405.50 | 409.60 | 483.33 | 407.55 |

| Kernel | Guard packed | Guard direct | Pack guarded | Pack plain | Interaction | Explicit FP32 − dot |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| batch.qkv | 57.34 | 51.20 | 10.24 | 4.10 | 6.14 | 0.00 |
| micro | 4.10 | 4.10 | 0.00 | 0.00 | 0.00 | 0.00 |
| batch.swiglu | 598.02 | 628.74 | 71.68 | 102.40 | -30.72 | -40.96 |
| ffn_down | 200.70 | 163.84 | 77.82 | 40.96 | 36.86 | -2.05 |

Conversion and sum without multiplication took 32.77 µs direct and 32.77 µs packed.

## [run-products-screen-3-dawn](evidence/products/run-products-screen-3-dawn.json)

Revision `201278b7d4b244b8d8bff85ecbf23a4e6ad941e7`

| Kernel | fp32 | guarded | packed | guarded-direct | direct | short | checked-short | reduce |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| batch.qkv | 69.63 | 131.07 | 73.73 | 118.78 | 69.63 | 69.63 | 86.02 | 69.63 |
| micro | 32.77 | 36.86 | 32.77 | 32.77 | 32.77 | 32.77 | 36.86 | 32.77 |
| batch.swiglu | 356.35 | 1013.76 | 421.89 | 950.27 | 317.44 | 344.06 | 552.96 | 315.39 |
| ffn_down | 411.65 | 638.98 | 448.51 | 569.34 | 413.70 | 413.70 | 487.42 | 409.60 |

| Kernel | Guard packed | Guard direct | Pack guarded | Pack plain | Interaction | Explicit FP32 − dot |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| batch.qkv | 57.34 | 49.15 | 12.29 | 4.10 | 8.19 | 0.00 |
| micro | 4.10 | 0.00 | 4.10 | 0.00 | 4.10 | 0.00 |
| batch.swiglu | 591.87 | 632.83 | 63.49 | 104.45 | -40.96 | -40.96 |
| ffn_down | 190.46 | 155.65 | 69.63 | 34.82 | 34.82 | -2.05 |

Conversion and sum without multiplication took 32.77 µs direct and 32.77 µs packed.
