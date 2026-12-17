# Full-precision FCC classical inputs (prep_fullprec_inputs.py)

- full-precision CSV: `fcc_classical_ext_all10_10masks_fullprec.csv` sha256 `e685953f5dca445e89a5bb1095e203372c950c95a4b7bddce2e260cf15327e7c`
- `results/sparse_lab/fcc_sparse_lab_classical.csv` sha256 `9d09c7d0b4da660512d434f40716f89929c16da4d11f2027388e9ca21381e5f4` (1680 rows) -> `fcc_sparse_lab_classical_fullprec.csv` sha256 `1ef532c5077ecad487cabcbf061d1a1de55f26751e94b5fb04743490e53d8481`
- `results/sparse_lab/fcc_mask_repeats.csv` sha256 `c8ea9bede54674d44533345cd1e26166ab1e71bbf91720e93957b3b574c19dd2` (3528 rows) -> `fcc_mask_repeats_fullprec.csv` sha256 `bbfb8a35882b4bfdaf9d68d63aa254a7d28c450b9e62fb6c5a2acea2b235f482`

Rows whose values differ from results/sparse_lab/ by more than 5-decimal rounding (refits, not rounding);
alpha = selected alpha-hat changed, offline / static / corrected = that R2 (or RMSE) changed:

## fcc_sparse_lab_classical.csv: 343 of 1680 rows

```
                           alpha  offline  static  corrected  any
base_model   mode                                                
Huber        ar1               0        0       0         14   14
             ar1_huber         0        0       0         13   13
             ema               0        0       0         14   14
             ema_adaptive      3        0       0         13   13
             mean_bias         0        0       0         23   23
             naive             0        0       0          8    8
             qin_obl           0        0       0          6    6
KSF-Net      ar1               0       20      22         22   23
             ar1_huber         0       20      22         22   24
             ema               0       20      22         21   22
             ema_adaptive      0       20      22         21   23
             mean_bias         0       20      22         24   24
             naive             0       20      22         20   22
             qin_obl           0       20      22         21   22
RandomForest ar1               0        3      12         10   12
             ar1_huber         0        3      12         11   13
             ema               0        3      12         10   12
             ema_adaptive      0        3      12          9   12
             mean_bias         0        3      12         16   16
             naive             0        3      12         11   13
             qin_obl           0        3      12         13   14
```

## fcc_mask_repeats.csv: 267 of 3528 rows

```
                         alpha  offline  static  corrected  any
base_model mode                                                
HistGBDT   mean_bias         0        0       0          1    1
Huber      ar1               0        0       0         41   41
           ar1_huber         0        0       0         49   49
           ema               0        0       0         41   41
           ema_adaptive      1        0       0         31   31
           mean_bias         0        0       0         55   55
           naive             0        0       0         26   26
           qin_obl           0        0       0         23   23
```

