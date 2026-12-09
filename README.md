# Predicció de fallades de discs durs (Backblaze Drive Stats)

Treball en parella de l'assignatura d'Aprenentatge Computacional. L'enunciat és a [`enunciat_treball.md`](enunciat_treball.md) (original a `enunciat_treball.pdf`).

Fem servir les dades diàries de discs durs de Backblaze (valors SMART i fallades) per predir si un disc fallarà en els propers 7, 30 o 60 dies. Comparem diversos models (gradient boosting, random forest i regressió logística, amb un model per franja de temps que dona una probabilitat acumulada), estudiem quant del senyal prové dels comptadors SMART que la mateixa Backblaze fa servir per decidir que un disc ha fallat, i simulem el manteniment predictiu amb un pressupost d'alertes setmanal.

## Documents

| Fitxer | Contingut |
| --- | --- |
| [`pla_projecte.md`](pla_projecte.md) | Pla del treball: preguntes, experiments (E1–E7), decisions i calendari |
| [`dataset/estudi_backblaze.md`](dataset/estudi_backblaze.md) | Estudi de viabilitat: dataset, objectiu, primers resultats i riscos |
| [`dataset/backblaze/context_processament.md`](dataset/backblaze/context_processament.md) | Com estan processades les dades, què fa cada script i què queda pendent |
| [`AGENTS.md`](AGENTS.md) | Convencions del repositori, per a nosaltres i per als assistents de codi |
| `.old/seleccio-dataset/` | Datasets que vam considerar abans de triar Backblaze |

Si feu servir Claude Code, creeu un `CLAUDE.md` local (no es versiona) amb la línia `@AGENTS.md` perquè llegeixi les convencions del projecte.

## Posada en marxa

### 1. Entorn de Python

Les llibreries es gestionen amb [uv](https://docs.astral.sh/uv/). Cadascú té el seu entorn `.venv/` local, que no es versiona.

```bash
# Si no tens uv: curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync            # crea .venv/ amb les versions exactes de uv.lock
```

- **Afegir una llibreria:** `uv add <paquet>`. Cal fer commit de `pyproject.toml` i de `uv.lock`.
- **Executar un script:** `uv run python ...`. No cal activar l'entorn.

### 2. Dades

Les dades no són al repositori (14 GB per trimestre en CSV). Per obtenir-les:

1. Descarrega el zip del trimestre des de la pàgina [Backblaze: Hard Drive Data and Stats](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data), per exemple `data_Q4_2025.zip`.
2. Descomprimeix cada trimestre en un directori nou:

   ```bash
   cd dataset/backblaze
   mkdir -p data/q4 && unzip data_Q4_2025.zip -d data/q4
   ```

3. Consolida'l a Parquet (uns 3 minuts per trimestre, ~900 MB de sortida):

   ```bash
   uv run python -I scripts/consolidate.py data/q4 data 2025Q4
   ```

   Això crea `data/panel/2025Q4.parquet` (una fila per disc i dia) i reconstrueix `data/drives.parquet` (una fila per disc) amb tots els trimestres de `data/panel/`. Un cop consolidat, els CSV i el zip es poden esborrar.

### 3. Processament i models

Tots els scripts s'executen des de `dataset/backblaze/` amb `uv run python -I scripts/<script>.py ...` i reben els camins com a arguments. Els detalls de cada pas (columnes, decisions i resultats) són a [`context_processament.md`](dataset/backblaze/context_processament.md). Els temps són aproximats; els passos marcats amb (H) es van executar al homelab (4 nuclis, 15 GB).

**Dades i taula de dates de referència** (un cop consolidats els sis trimestres, del Q1 2025 al Q2 2026):

```bash
uv run python -I scripts/presence.py data                 # presència diària de cada disc (data/presence*.parquet), ~3 min
uv run python -I scripts/build.py data out/landmarks      # un fitxer per dimecres amb variables i etiquetes, ~4 min
uv run python -I scripts/daily_stats.py data out          # estadístiques diàries i historial de fallades, ~2,5 min
```

**Models i avaluació:**

```bash
uv run python -I scripts/learning_curve.py out/landmarks data out/lc --jobs 4         # (H) mida de la mostra de negatius, 5-8 h
uv run python -I scripts/cv_models.py out/landmarks data out/cv --jobs 4              # (H) validació creuada per disc: GB, logística i RF
uv run python -I scripts/test_eval.py out/landmarks data out/cv out/test --jobs 4     # (H) avaluació única al test separat en el temps
uv run python -I scripts/feature_ladder.py out/landmarks data out/cv out/ladder --failure-history out/failure_history.parquet  # (H) E1
uv run python -I scripts/baselines.py                     # regles de referència R1-R3 al desenvolupament
uv run python -I scripts/small_tree.py                    # arbre poc profund dibuixat (figures arbre_*.png)
uv run python -I scripts/kaplan_meier.py data/drives.parquet out/test/test_pred_calibrated.parquet out   # E7, segons
uv run python -I scripts/validation_e6.py out/landmarks data out/e6 --jobs 8         # E6, ~6 min
```

`kaplan_meier.py` necessita `out/test/test_pred_calibrated.parquet`, que escriu el notebook `10_calibratge.py` amb `-- --write 1`.

Els resultats petits (CSV, JSON, logs i figures de `out/`) estan versionats. Els `.parquet` de `out/` i els HTML dels notebooks no hi són perquè es poden regenerar.

`explore.py` i `model.py` són de la primera versió (un sol trimestre i un sol fitxer de dates) i ja no formen part del flux.

### 4. Notebooks de marimo

L'anàlisi i les figures per a la presentació són notebooks de [marimo](https://marimo.io/), guardats com a fitxers `.py` normals a `notebooks/`. Només llegeixen sortides ja processades de `out/` i `data/`.

```bash
uv run marimo edit notebooks/<nom>.py    # editar
uv run marimo run notebooks/<nom>.py     # veure com a aplicació, sense codi
uv run marimo export html notebooks/<nom>.py -o <fitxer>.html -- --write 1   # executar i desar CSV i figures
```

| Notebook | Contingut |
| --- | --- |
| `01_dades.py` | El parc de discs, les fallades per setmana i l'efecte de Nadal en el registre de fallades |
| `01b_etiquetes.py` | Com es construeix l'etiqueta i què vol dir que Backblaze decideixi la fallada |
| `02_corba_aprenentatge.py` | Corba d'aprenentatge: per què s'entrena amb el 15 % dels discs sense fallada |
| `03_cross_validation.py` | Partició temporal, etiquetes y_t, altres validacions (E6) i validació creuada contra test |
| `04_baselines.py` | Regles de referència (R1, R2, R3 i taxa per model i edat) al desenvolupament: detecció per pressupost i ordenació |
| `04_fine_tuning.py` | Cerca d'hiperparàmetres, models contra regles i formulació per horitzons contra franges |
| `05_test.py` | Resultats al test: escala de complexitat (R2, LR, RF, GB) amb IC per bootstrap per disc i robustesa per segments |
| `06_senyal.py` | D'on ve el senyal (Q0): escala de variables (E1), discs bruts i nets (E2) i resum de SHAP |
| `07_interpretabilitat.py` | Permutació per grups i SHAP del gradient boosting per franges, amb exemples d'alertes |
| `08_aplicacio.py` | Aplicació (E5): corba de pressupost i estalvi relatiu segons el cost ρ |
| `09_kaplan_meier.py` | Supervivència observada per grup de risc (E7) |
| `10_calibratge.py` | Calibratge de les probabilitats; amb `-- --write 1` desa `test_pred_calibrated.parquet` |

Els que admeten `-- --write 1` desen CSV a `out/` i figures a `out/figures/`. Comprova'ls amb `uv run marimo check notebooks/<nom>.py`.

## Estructura

```
projecte/
├── README.md, AGENTS.md
├── pyproject.toml, uv.lock, .python-version   # entorn (uv)
├── enunciat_treball.{pdf,md}, pla_projecte.md
├── notebooks/                    # notebooks de marimo (anàlisi i figures)
├── dataset/
│   ├── estudi_backblaze.md
│   └── backblaze/
│       ├── context_processament.md   # estat del processament, resultats i pendents
│       ├── scripts/              # processament i models (vegeu el pas 3)
│       ├── data/                 # (no versionat) zips, panel/*.parquet, drives.parquet, presence.parquet
│       └── out/                  # resultats; els *.parquet i els HTML no es versionen
│           ├── landmarks/        # (no versionat) un fitxer per data de referència
│           ├── lc/, cv/, test/   # corba d'aprenentatge, validació creuada i test
│           ├── ladder/, senyal/  # E1 i E2
│           ├── interpretabilitat/, aplicacio/, e6/
│           └── figures/          # figures per a la presentació
└── .old/                         # selecció de dataset (històric)
```

## Terminis

- **13 de desembre, 23:59:** entrega al Campus Virtual de la presentació en PDF i d'un zip amb el codi.
- **14 i 16 de desembre:** presentació de 8 minuts, repartits a parts iguals entre els dos membres.

## Llicència de les dades

Les dades són de Backblaze. Es poden fer servir lliurement si se cita la font i no es venen.
