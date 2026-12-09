# Context: processament de dades de Backblaze

Estat a 5-12-2026. L'estudi de viabilitat i els resultats són a `../estudi_backblaze.md`. Aquest fitxer recull com estan processades les dades i què queda pendent.

## Objectiu del projecte

- Dataset: Backblaze Drive Stats (fallades de discs durs), per a l'assignatura d'Aprenentatge Computacional.
- Requisits del professor:
  - Construir l'objectiu fixant un horitzó de temps t (el disc falla abans de t).
  - Entrenar diversos models per horitzó o per franja de temps per obtenir una probabilitat acumulada.
  - Centrar el treball en l'aplicació del model.
  - Els creadors del dataset no poden haver publicat la mateixa anàlisi.
- Enfocament: predir fallades a 7, 30 i 60 dies per fer manteniment predictiu.
- Reserva important: Backblaze decideix que un disc ha fallat en part pels comptadors SMART 5, 187, 188, 197 i 198, que el model també fa servir com a variables.

## Entorn

- Python: entorn gestionat amb uv des de l'arrel del projecte (`pyproject.toml`, `uv.lock`). Els scripts s'executen amb `uv run python -I scripts/<script>.py ...` des de `dataset/backblaze/`.
- Els scripts s'executen des de `backblaze/` i reben els camins com a arguments.

## Dades disponibles

| Fitxer | Contingut |
| --- | --- |
| `data/zip/data_<trimestre>.zip` | Zips originals del Q1 2025 al Q2 2026 (7,3 GB). Els CSV s'han esborrat després de consolidar |
| `data/panel/<trimestre>.parquet` | Sis panels (2025Q1 … 2026Q2), una fila per disc i dia, un grup de files per dia, zstd. 5,1 GB en total, 546 dies |
| `data/panel/<trimestre>_columns.csv` | Proporció d'absents de cada SMART `_raw`. Els sis trimestres tenen les mateixes 93 columnes i en conserven les mateixes 63 |
| `data/drives_q/<trimestre>.parquet` | Agregació per disc de cada trimestre (pas intermedi de `drives.parquet`) |
| `data/drives.parquet` | Una fila per disc: 372.456 discs, 6.861 fallades. Censura: `alive_at_end` 355.203, `left_data` 10.392 |
| `out/daily_stats.parquet`, `landmark_stats.parquet`, `failure_history.parquet`, `drive_onsets.parquet` | Sortides de `daily_stats.py` (sèries diàries, vegeu més avall) |
| `out/figures/*.png` | Figures del notebook `notebooks/01_dades.py` |
| `data/presence.parquet`, `data/presence_days.parquet` | Sortides de `presence.py`: un bit per disc i dia (1,4 MB) i, per dia, discs presents, esperats i caigudes generals |
| `out/landmarks/L=<data>.parquet` | Sortida del `build.py` nou: 65 dimecres (dev 40, gap 8, test 17), 21,4 M de files, 600 MB. Resum per data a `out/build_summary.csv` |
| `out/results_*.csv`, `model_log.txt`, `perm_importance_rf_t30.csv`, `cumulative_vs_km.csv` | Resultats de l'estudi amb el Q4 2025 sol |

## Flux de processament

1. **`scripts/consolidate.py <dir csv> <dir sortida> <etiqueta>`**, per exemple `consolidate.py data/q4 data 2025Q4`. Triga uns 200 s per trimestre.
   - Primer pas: llegeix els CSV dia a dia amb un esquema comú. Inclou la unió de tots els SMART `_raw` (93 columnes) i compta els valors absents.
   - Segon pas: conserva les columnes amb menys d'un 99,9 % de valors absents (63 de 93) i codifica `model`, `datacenter` i `is_legacy_format` com a diccionari.
   - Desa l'agregació per disc del trimestre a `drives_q/<etiqueta>.parquet` i reconstrueix `drives.parquet` combinant **totes** les agregacions. Així mai no hi ha més d'un trimestre a memòria, i per afegir un trimestre només cal consolidar-lo.
   - Els lectors del panel han d'unificar els esquemes dels trimestres (`pa.unify_schemas`), com fa `build.py`, per si algun trimestre conservés columnes diferents.
   - Triga uns 4 min per trimestre en aquesta màquina (Windows). Els CSV de cada trimestre es descomprimeixen en un directori nou `data/csv_<etiqueta>/` i s'esborren després.
   - Columnes de `drives.parquet`:
     - Identificació: `serial_number`, `model`, `capacity_bytes`, `datacenter`.
     - Període observat: `first_seen`, `last_seen`, `n_days`.
     - Fallada: `fail_date` (primera fallada en tot el període), `failed`, `end_date`, `duration_days`.
     - Presència: `absent_days` (dies sense fila entre `first_seen` i `last_seen`) i `n_quarters`.
     - `censoring`: `failed` (945 discs), `alive_at_end` (338.815) o `left_data` (1.904).
     - Hores d'ús (SMART 9): `power_on_hours_first` i `power_on_hours_last`.
2. **`scripts/presence.py <dir data>`**, per exemple `presence.py data`. Uns 3 min. Llegeix només `date` i `serial_number` dia a dia i escriu:
   - `data/presence.parquet`: per disc (mateix ordre que `drives.parquet`), `bits` de 69 bytes amb `np.packbits(..., bitorder="little")`; el bit i diu si el disc té fila el dia i (0 = 1-1-2025).
   - `data/presence_days.parquet`: per dia, `n_present`, `n_expected` (entre `first_seen` i `last_seen` o la fallada), `absent_share` i `outage` (> 5 %).
   - Comprovat: els bits quadren amb `n_days`, `first_seen` i `last_seen` de tots els discs. Només hi ha una caiguda general, el 12-5-2025 (22,3 % dels esperats; el 29 % que es deia abans comparava amb els presents). La resta de dies no passen del 0,8 %, així que el llindar del 5 % no és delicat.
3. **`scripts/build.py <dir data> <dir sortida>`**, per exemple `build.py data out/landmarks`. Uns 4 min, una sola passada pel panel. Reescrit el 22-11-2026 (tasca #32).
   - Dates `L`: tots els dimecres del 5-2-2025 al 29-4-2026, un fitxer per data, amb `split` = `dev` (fins al 5-11-2025, 40), `gap` (8) o `test` (des del 7-1-2026, 17).
   - Població (decisió 19, 24-11-2026): discs vistos dins de [L−7, L] que no han fallat a L o abans, amb els valors de la seva última fila; `days_since_seen` = dies des d'aquesta fila. S'exclouen els discs absents a L que no tornen mai sense fallar (etiquetes desconegudes a tots els horitzons). `model` i `capacity_bytes` surten de `drives.parquet`.
   - Variables: G0 (`model`, `manufacturer`, `capacity_bytes`, `age_years`), G1 (SMART 1, 7, 10, 12, 183, 184, 189, 190, 192, 193, 194, 199, 240, 241, 242 i `d30_241`, `d30_242`), G2 (SMART 5, 187, 188, 197, 198 crus), G3 (`d1_`, `d7_`, `d30_` de cada comptador d'error) i GO (`absent_30` sense dies de caiguda general, `days_since_return`, `days_since_first`, `seen_at_start`, `days_since_seen`).
   - Canvis: últim valor a L menys l'última fila del disc dins de [L−k−7, L−k]; NaN si no n'hi ha. A la primera data la finestra de 30 dies queda retallada a l'1-1-2025.
   - Etiquetes: `event`, `t_obs` (fins a la fallada o fins a `last_seen` de tot el període) i `y_7`, `y_30`, `y_60` (NaN si el disc surt abans de L+t sense fallar). Les franges es deriven de `t_obs` i `event`.
   - No aplica la censura de festes, ni mostreig ni imputació: es fan en llegir (tasca #34).
   - SMART 1, 7, 10, 188, 192, 193, 241 i 242 es guarden en float64 perquè passen de 2^24.
4. **`scripts/daily_stats.py <dir data> <dir sortida>`**, per exemple `daily_stats.py data out`. Uns 2,5 min. Recorre el panel dia a dia una sola vegada amb estat vectoritzat per disc (màscara de bits de presència de 64 dies, últim valor de la suma dels comptadors d'error) i escriu:
   - `daily_stats.parquet`: per dia, discs actius, primeres fallades, discs nous, que tornen i que surten sense fallar, discs amb algun comptador d'error > 0, amb pujada i amb primera pujada.
   - `landmark_stats.parquet`: per a cada dimecres, proporció de discs amb dies absents i amb pujades de comptadors als 7 i 30 dies anteriors.
   - `failure_history.parquet`: per a cada disc que falla, dies absents als 7 i 30 dies anteriors, dies des de l'observació anterior, comptadors a la fallada, data de la primera pujada i de l'última.
   - `drive_onsets.parquet`: data de la primera pujada observada (de 0 a > 0) de cada disc.
5. **`scripts/explore.py <landmarks>`** (format antic d'un sol fitxer; cal adaptar-lo): recomptes per horitzó, regla de Backblaze (algun comptador d'error > 0) i valors absents per model.
6. **`scripts/model.py <landmarks> <dir sortida>`** (format antic; cal adaptar-lo):
   - Models: regressió logística, k-NN, Naive Bayes, arbre, random forest i SVM.
   - Validació: `GroupKFold` per disc (3 grups).
   - Entrenament: totes les fallades i una mostra de discs sense fallada, amb les probabilitats corregides per la mida de la mostra.
   - Transformacions: `log1p` als SMART i logaritme amb signe als `d7`.

**Atenció:** amb sis trimestres, el Q4 2025 aporta 932 fallades noves en lloc de 945: 13 discs ja havien fallat en un trimestre anterior i ara només es compta la primera fallada. Els recomptes de l'estudi (323, 1.422 i 2.331 a 7, 30 i 60 dies) es van fer amb el Q4 sol i no coincidiran exactament amb la taula nova.

## Anàlisi de Nadal (fet el 20-11-2026)

Notebook `notebooks/01_dades.py`, amb dades fins al 4-1-2026 (regla del pla, secció 1.5 bis). Resum:

- **La caiguda comença la setmana de Thanksgiving (17-11), no per Nadal.** Del 17-11-2025 al 4-1-2026, 1,80 fallades per 100.000 discs-dia contra 4,14 les set setmanes anteriors (−57 %). Les pujades de comptadors d'error augmenten un 10 % i les primeres pujades no canvien. Els discs es deterioren igual i se'n declaren menys com a fallats.
- **És retard en la retirada** (matisat el 25-11: les fallades no es recuperen després; vegeu la revisió de sota): al desembre només un 1,0 % dels discs amb primera pujada d'errors consten com a fallats en 14 dies (1,8–2,2 % de setembre a novembre). Les fallades del desembre són més evidents: més comptadors > 0 i més absències prèvies.
- **No hi ha acumulació clara al gener de 2025** (+6 % i +10 % les dues primeres setmanes senceres).
- **Etiquetes de desenvolupament afectades:** a 7 dies cap, a 30 dies 3 dates (unes 150 fallades que falten), a 60 dies 7 dates (unes 1.000, fins a un 45 % de la taxa a la data del 5-11).
- **Dia de la setmana:** les fallades es registren un 35 % menys en diumenge i dilluns, i les sortides sense fallar es concentren en dilluns. Les dates setmanals sempre en dimecres neutralitzen l'efecte.
- **Caiguda de reporting el 12-5-2025:** 70.446 discs absents aquell dia (22 % dels esperats). Infla els dies d'absència de les dates de maig i juny.

**Revisió amb tot el període (25-11-2026).** Resposta del professor a la pregunta 2: el submostreig està bé (no és el seu estil, però dona millors resultats). La caiguda de festes només justifica tractar-les a part si després el ritme torna a pujar. Ara `01_dades.py` mostra les dades fins al 30-6-2026, incloent-hi el test (només taxes descriptives), amb una figura nova, `out/figures/nadal_balanc.png`:

- **El ritme torna a pujar, i la decisió i el split es mantenen.** Les pujades de comptadors d'error no baixen mai. Les fallades registrades tornen a pujar just després de Reis: 2,8 per 100.000 discs-dia la primera setmana de gener, 3,2–3,3 al gener–febrer i 4,55 (nivell normal) del març al juny, contra 4,14 abans de festes.
- **Les fallades de festes no es recuperen més tard** (unes 390 que falten, sense cap excés al gener). Per això es diu «durant les festes es registren menys fallades», no «es retiren més tard». La pujada de l'abril–maig de 2026 és de models antics i no s'atribueix a les festes.
- **Primeres dates de test:** les etiquetes de gener miren cap al gener–febrer, que té un 20 % menys de fallades registrades. Es manté la prova de sensibilitat de treure les dues primeres dates de test, i les mètriques es donaran també per data.
- La setmana del 5 al 11-1-2026 surten 4.640 discs sense fallar (unes sis vegades el nivell de la tardor). Hipòtesi per comprovar: discs deteriorats no retirats per festes que surten sense constar com a fallada.

**Mesura de l'error d'etiqueta** (`notebooks/01b_etiquetes.py`, 20-11-2026). Mostra de les 40 dates de desenvolupament amb tots els discs que fallen i un 5 % de la resta, amb pesos; es desa a `out/label_study.parquet`. Models GB i logística, validació creuada per disc, t = 30 i 60:

- **Dependència de la regla humana:**
  - La regla del tècnic (comptadors que pugen) ja captura un 46 % de les fallades a 30 dies amb l'1 % d'alertes. El GB en captura un 52 %.
  - Tots dos gairebé no troben les fallades netes (sense errors; un 24 % de les positives): 0,7 % i 3 %. El GB sense els 5 comptadors en troba un 27 %.
- **Falsos positius:** un 9 % fallen entre 30 i 90 dies després (contra un 0,15 % dels TN) i un 96 % ja tenen errors. Comptant-los com a encerts, la precisió passa d'un 6 % a un 14 %.
- **Festes, t = 60:**
  - Entrenar amb les etiquetes contaminades no canvia el rànquing (B − A en recall: −0,002 [−0,006, 0,001]), però rebaixa un 4 % les probabilitats.
  - El model recalibrat estima que falten unes 1.950 fallades-etiqueta a les 7 dates afectades (32 %). El control a les dates netes dona +2 %.
- **Soroll simulat:** amagant fins a la meitat de les fallades, el recall@1 % no es mou (0,46). La calibració relativa cau com 1 − p.
- **Sobreajust per disc:** amb fulles de 200 files, el GB preveia 2,2 vegades les fallades en discs nous. Cal regularitzar fort (fulles de 2.000 files) i, tot i així, queda un excés del 25–30 % amb una mostra del 5 %. Per a `build.py`, cal pensar en una mostra de negatius més gran o recalibrar.

**Opció triada** (decidida el 24-11-2026, Vikunja #70):

- Censura administrativa al **16-11-2025** per a les etiquetes de desenvolupament. Per a l'horitzó t només entren les dates amb L + t ≤ 16-11-2025, i al model per franges es censuren les franges posteriors.
- Sense variable de calendari.
- El test comença el 7-1-2026, amb una comprovació de sensibilitat sense les dues primeres dates.
- Dies d'absència sense comptar els dies de caiguda general (més del 5 % del parc absent).
- **Cap dada posterior al tall a l'entrenament.** Les etiquetes de desenvolupament es recalculen en llegir amb la informació fins al 16-11-2025: fallada si `fail_date` ≤ tall, i viu fins a L + t només si el disc té fila a L + t o després **i abans del tall** (presència), no amb el `last_seen` de tot el període que porta `t_obs`. Les llistes de models freqüents, medianes i calibratge, només amb el desenvolupament.

## Resultats del `build.py` nou

**Versió del 24-11-2026 (població dels 7 dies anteriors), la vigent.** 5,5 min.

| Bloc | Dates | Files | Positius y_7 / y_30 / y_60 | Absents el dia L |
| --- | --- | --- | --- | --- |
| dev | 40 | 12.837.652 | 3.438 / 15.075 / 28.977 | 8.081 |
| gap | 8 | 2.706.352 | 347 / 1.520 / 3.693 | 5.058 |
| test | 17 | 5.826.781 | 1.632 / 7.277 / 14.516 | 10.320 |

- Ara 5.417 de les 5.714 primeres fallades (94,8 %) cauen a la franja (0, 7] d'un dimecres, contra 4.862 (85 %) abans. Les 297 que falten són discs absents més de 7 dies abans de fallar o que apareixen després del dimecres.
- Discs exclosos per marxar sense tornar ni fallar: 4.495 files a dev i 4.369 a test.

**Versió del 22-11-2026 (només discs amb fila el dia L), substituïda:**

| Bloc | Dates | Files | Positius y_7 / y_30 / y_60 | Discs positius a 60 dies |
| --- | --- | --- | --- | --- |
| dev | 40 | 12.829.571 | 3.152 / 14.426 / 28.178 | 3.867 |
| gap | 8 | 2.701.294 | 311 / 1.427 / 3.547 | — |
| test | 17 | 5.816.461 | 1.399 / 6.509 / 13.374 | 2.359 |

- Etiquetes desconegudes: menys d'un 0,7 % a cada horitzó. Canvis a 30 dies amb NaN: un 1,9 % (gairebé tots discs vistos fa menys de 30 dies).
- El 98,9 % de les files tenen `absent_30` = 0. A dev, la taxa de y_30 és del 0,96 % amb absències i del 0,107 % sense (unes 9 vegades).
- El 12-5-2025 no infla `absent_30` a les dates de maig.
- Es veu la caiguda de festes: y_60 baixa de ~800 per data a l'estiu a 403 el 5-11-2025.

**Per què es va canviar la població (decisió 19).** De les 5.714 primeres fallades entre el 5-2-2025 i el 6-5-2026, 852 (15 %) no cauen a la franja (0, 7] de cap dimecres: 832 són discs que no tenien fila el dimecres anterior (forat mitjà de 5 dies, un quart tornen el dia abans de fallar) i 20 apareixen per primera vegada després. Són precisament els discs que GO vol captar. Es va decidir el 24-11-2026 fer servir els discs vistos dins de [L−7, L].

## Validació creuada al homelab (scripts del 24-11-2026)

Dos scripts que s'executen al homelab, en aquest ordre, des de `dataset/backblaze/`. Necessiten `out/landmarks/`, `data/drives.parquet` i `data/presence.parquet`.

1. **`scripts/learning_curve.py out/landmarks data out/lc --jobs N [--max-mem-gb 12]`** (decisió 9). Corba d'aprenentatge amb hiperparàmetres fixos (gradient boosting, gradient boosting amb fulla escalada i logística), per a les franges i y_30. Eixos: fracció de discs negatius {1, 2, 5, 15, 30, 50, 100} % amb totes les seves dates, i aprimament de dates {1, 1/3, 1/10} igual per a positius i negatius. Uns 5–8 h, 756 entrenaments; el gradient boosting amb totes les dades arriba a 9–10 GB i la logística a 14 GB (per defecte se salta el que passa de 12 GB). Resultat: `out/lc/lc_recommendation.json` amb la mida més petita a una desviació estàndard de la millor.
2. **`scripts/cv_models.py out/landmarks data out/cv --jobs N [--neg-drive-frac F] [--date-step 1]`** (E3). Cerca d'hiperparàmetres de gradient boosting i logística amb `GroupKFold` per disc (K = 3, per hash), horitzons separats i franges, regla d'una desviació estàndard. Per defecte entrena amb el 15 % dels discs negatius (mida triada amb la corba d'aprenentatge, 25-11-2026). Unes 8–14 h: la part lenta és la logística L1 (`saga`, un sol fil). Amb `--models gb` i després `--models lr` al mateix directori es pot tenir el GB primer. Exposa les funcions comunes (etiquetes estrictes, particions, mostreig, mètriques) que també fa servir `learning_curve.py`.

Tots dos només llegeixen les 40 dates de desenvolupament, tornen a calcular les etiquetes amb el tall estricte del 16-11-2025, desen cada resultat de seguida (es poden reprendre) i registren el calibratge mitjà (probabilitat corregida / taxa observada) per detectar errors de mostreig. Els CSV, JSON, PNG i logs de `out/lc/` i `out/cv/` es versionen; els parquet de prediccions, no.

3. **`scripts/test_eval.py out/landmarks data out/cv out/test --jobs N [--models gb,lr] [--n-boot 1000] [--quick]`** (1-12-2026). Avaluació final al test separat en el temps. Entrena les configuracions one-SD de `out/cv/best_configs.json` (GB i logística, formulacions a i b1, 15 % dels negatius) amb totes les dates de desenvolupament i etiquetes estrictes al 16-11-2025, i puntua les 17 dates de test (etiquetes fins al 30-6-2026). Inclou les regles R1–R3 i la taxa per model i edat; la millor regla de cada objectiu es tria amb el desenvolupament. Bootstrap per disc aparellat (IC 95 %) de PR-AUC i recall@1 % i de les diferències gb−lr, gb−millor regla, gb_b1−gb_a. Segments: tot el test, discs nous (no vistos al desenvolupament) i test des del 21-1-2026. Mètriques per data i E4 al test. Estimació: 40–60 min i 7–9 GB (no comprovat; només s'ha executat `--quick`). Es versionen els CSV, JSON i log de `out/test/`; no els `test_pred_*.parquet` (columnes `date`, `serial_number`, `new_drive`, `y_*`, `p_*` per a a, `h_*` i `cum_*` per a b1) ni `test_baselines.parquet`.

**Resultats de la validació creuada** (`out/cv/`, 25-11-2026; notebook `notebooks/04_fine_tuning.py`):

- Recall@1 % one-SD: GB 0,645 / 0,541 / 0,480 (7 / 30 / 60 dies), logística L2 0,58 / 0,50 / 0,43, millor regla (R2) 0,50 / 0,41 / 0,35. Precisió del GB a l'1 %: 1,7 %, 6,4 % i 11,3 %.
- La graella del GB es mou dins d'1–1,8 punts (com la desviació entre folds); la logística és plana a partir de C = 0,01.
- b1 no té cap corba acumulada que baixi (a: 14,5 % dels discs amb GB, 3,8 % amb logística) i amb GB guanya una mica (+0,5 punts de recall@1 % a 30 dies, PR-AUC més alt a tots els folds).
- Pendents de revisar: el fold 1 calibra a 1,2–1,4 en tots els models (taxa observada un 7 % més baixa, no ho explica tot); la logística L1 surt ~7 vegades massa alta ja a la mostra d'entrenament (probablement `saga` s'atura massa aviat); R3 detecta menys que R1 (0,17 contra 0,39 a 7 dies).

**Etiquetes estrictes (comprovat):** respecte de les desades, només canvien 338, 434 i 633 files (y_7, y_30, y_60), totes de 0 a desconegut. Positius al desenvolupament: y_7 3.438, y_30 14.038, y_60 24.569.

**Avís sobre el mostreig de negatius:** no s'han d'aprimar les dates dels negatius amb un subconjunt global mentre es guarden els positius de totes les dates. `days_since_first` amb `seen_at_start` identifica la data, i el model aprèn «data fora de la mostra de negatius ⇒ positiu» (en una prova, probabilitats unes 180 vegades massa altes). Es mostreja per disc amb totes les dates; si s'aprimen dates, ha de ser igual per a les dues classes o amb una fase diferent per disc.

## Resultats al test (`out/test/`, 1-12-2026)

Notebook `notebooks/06_test.py`. Recall@1 % a tot el test (17 dates, 7-1 – 29-4-2026), IC 95 % per bootstrap per disc:

- GB 0,651 / 0,621 / 0,559 (7 / 30 / 60 dies), logística 0,624 / 0,571 / 0,505, R2 0,495 / 0,449 / 0,397. GB − logística +2,7 / +4,9 / +5,4 punts i GB − R2 +15,6 / +17,2 / +16,2, cap IC inclou 0. Precisió del GB a l'1 %: 1,8 %, 7,8 % i 14,0 %.
- b1 − a: −0,3 punts (IC inclou 0); amb a, el 6,4 % dels discs tenen una corba acumulada que baixa, amb b1 cap. **El model que es presenta és el GB b1.**
- Sense les dues primeres dates (des del 21-1), pràcticament igual.
- Discs nous (no vistos al desenvolupament; 45 / 57 / 74 discs positius): GB 0,51 / 0,47 / 0,39 amb IC de ±12–15 punts; supera R2, però no es distingeix de la logística i R1/R3 hi queden a prop.
- **Test millor que la CV per composició, no pel model:** els positius del test tenen més sovint algun comptador d'error a L (a 30 dies, 76 % contra 69 %). El GB detecta el 76–84 % dels positius amb errors i només el 2–11 % dels nets. La composició explica un 70–78 % de la millora; la proporció varia molt en el temps (2025: del 80 % al 60 %; 2026: del 64 % al 82 %). L'ordre entre models sí que és estable.

## Calibratge (`notebooks/07_calibratge.py`, 1-12-2026)

- Desenvolupament quasi calibrat (GB a 1,15 / 1,05 / 1,06). Al test el GB preveu massa fallades: 2,14 / 1,66 / 1,42 a gener–febrer i 1,60 / 1,21 / 1,14 a març–abril; a l'abril torna a estar gairebé calibrat. L'excés és de tots els models de disc i també dels discs nous: és deriva de la taxa de base (gener–març amb poques fallades registrades), no un segment concret.
- Mètodes (GB b1, avaluats a març–abril): Platt ajustat a les OOF del desenvolupament baixa la ràtio a 1,36 / 1,14 / 1,10 i millora la log loss un 1,5–3,3 % (IC exclou 0). El recalibratge temporal (gener–febrer → març–abril) sobrecorregeix (0,71–0,81). La isotònica crea empats i baixa una mica la PR-AUC.
- **Decisió:** probabilitats del GB b1 amb Platt del desenvolupament per franja i acumulada refeta (`out/test/test_pred_calibrated.parquet`, columnes `gb_h_*` i `gb_cum_*`; no es versiona; s'escriu amb `uv run marimo export ... -- --write 1`). L'excés que queda (1,52 / 1,29 / 1,20 a tot el test) es presenta com a deriva. En producció: vigilar setmanalment la ràtio a 7 dies com a alarma i reentrenar. El calibratge no canvia les alertes.

## Kaplan-Meier per grup de risc (E7, 5-12-2026)

`scripts/kaplan_meier.py data/drives.parquet out/test/test_pred_calibrated.parquet out [--score gb_cum_60] [--date 2026-01-07]` (Sergi, revisat el 5-12) i notebook `notebooks/09_kaplan_meier.py`, que fa servir les mateixes funcions i no escriu res. A la primera data de test (7-1-2026) es fan quatre grups amb `gb_cum_60` (0,1 %, 0,1–1 %, 1–10 %, la resta) i es calcula la supervivència observada fins al 30-6-2026 (174 dies). Els discs que surten de les dades es censuren a `last_seen`; una fallada el mateix dia L no compta. 339.246 discs, 2.260 fallades. Sortides: `out/kaplan_meier_{resum,corbes}_gb_b1_cal.csv` i `out/figures/kaplan_meier_*gb_b1_cal*.png`. Els `*_gb_b1.csv` són la mateixa anàlisi sense calibrar (amb grups pràcticament iguals).

| Grup | Discs | Vius a 60 d | 120 d | 174 d |
| --- | --- | --- | --- | --- |
| 0,1 % amb més risc | 340 | 61,1 % | 38,8 % | 31,2 % |
| 0,1–1 % | 3.053 | 94,8 % | 83,7 % | 78,4 % |
| 1–10 % | 30.532 | 99,4 % | 98,4 % | 97,6 % |
| La resta | 305.321 | 99,95 % | 99,86 % | 99,78 % |

Prevista (mitjana de `gb_cum_t`) contra observada (1 − S(t)) a 7 / 30 / 60 dies: al 0,1 % amb més risc 13,0 / 41,5 / 54,4 % contra 3,8 / 20,0 / 38,9 % (ràtio 3,4 / 2,1 / 1,4); als altres grups la ràtio és 1,3–1,7, com l'excés general de gener. **El grup de més risc està sobreestimat més enllà de la deriva**, sobretot a 7 dies: el Platt per franja no corregeix la cua alta. L'ordre i la separació entre grups sí que són clars.

## Aplicació (E5, `notebooks/05_aplicacio.py`, 5-12-2026)

Simulació d'alertes setmanals al test amb el GB b1 (`cum_t`), contra RF, logística, R2 i R3. Uns 60 s. Amb `-- --write 1` desa els CSV a `out/aplicacio/` i les figures `out/figures/aplicacio_*.png` (versionats; l'HTML no). Les alertes es trien entre tots els discs de cada data (també els d'etiqueta desconeguda), així que la detecció a l'1 % pot diferir en la tercera xifra de `06_test.py`.

- **Corba de pressupost** (y_30): GB 24 % al 0,1 % i 62 % a l'1 %; R2 12 % i 45 %. R2 s'estanca a ~45 % a partir del 0,9 % (els discs sense cap pujada queden empatats); R3 només puja a partir de l'1 %.
- **Cost** (encert = y_30; actuar = 1, fallada no avisada = ρ). k triat amb les OOF del desenvolupament i aplicat al test, estalvi relatiu amb IC per bootstrap per disc (1.000 rèpliques):
  - ρ = 5: k = 0,056 % (191 alertes/setmana), 8,9 % (7,6–10,3); R2 amb el mateix k −0,9 % (perd diners). Amb l'1 % fix, −121 %.
  - ρ = 20: k = 0,32 % (1.072), 32,3 % (30,3–34,3); R2 13,9 %.
  - ρ = 100: k = 2 % (6.696), 53,4 % (51,4–55,3); R2 29,8 %.
  - GB − R2 al mateix k: +9,8 / +18,4 / +23,6 punts, cap IC inclou 0. L'òptim mirant el test només guanya 1–2 punts més.
  - **La regla p > 1/ρ amb `gb_cum_30` calibrat funciona** (11,6 / 33,3 / 53,9 %, igual o millor que el k del desenvolupament), malgrat la sobreestimació de la cua. Probablement perquè els llindars 1/ρ = 0,2 / 0,05 / 0,01 cauen a la zona del 0,1–1 %, que està ben calibrada, i l'excés de la cua només afecta discs que s'avisarien igualment (no comprovat a fons).
- **Simulació per disc** (0,1 %, 343 alertes/setmana; 2.086 discs fallen dins de 30 dies d'alguna data): el GB avisa el 40,5 / 35,4 / 30,8 % amb marge ≥ 1 / 7 / 14 dies (el màxim possible amb dates setmanals és 100 / 96 / 93 %); antelació mediana 30 dies. Alertes noves per setmana: 147 (la llista es repeteix). Dels discs avisats, el 55 % fallen en 60 dies; R2 avisa més discs diferents (238 nous/setmana) i només en fallen el 26 %. A l'1 %: 72 / 67 / 62 %, antelació mediana 47 dies, 624 alertes noves/setmana.
- **Classes d'urgència** per percentil (urgent 0,1 % per `cum_7`, programar 0,5 % per `cum_30`, vigilar 1 % per `cum_60`): taxes de fallada a 30 dies de 30 / 8,4 / 2,8 / 0,05 %, ben ordenades. Però el «quan» és feble: dels urgents, només el 8,7 % fallen en 7 dies; de les fallades de 0–7 dies, el 31 % eren urgents, de les de 7–30 el 22 % i de les de 30–60 el 13 %. **El model sap quins discs fallaran millor que quan.**

## Senyal (Q0: E1, E2, SHAP i arbre; `notebooks/04_senyal.py`, 5-12-2026)

El notebook reuneix E1 (`out/ladder/`), la permutació i el SHAP (`out/interpretabilitat/`) i l'arbre del Sergi (figures `arbre_*.png`), i calcula **E2 al test amb la definició estricta**. Uns 60 s. Amb `-- --write 1` desa `out/senyal/e2_*.csv` i `out/figures/senyal_e1_escala.png`, `senyal_e2_segments.png` (versionats; l'HTML no). Els cinc comptadors a L surten de `out/landmarks/L=<data>.parquet` (unió per data i disc); les fallades netes, de `err_at_fail == 0` a `out/failure_history.parquet`.

- **Segments al test** (files disc × data): marcat (algun comptador > 0) 8,3 % de les files i 78 / 76 / 74 % de les fallades a 7 / 30 / 60 dies; net amb absents (cap > 0, algun absent) 63,9 % i 14–17 %; **net estricte** (els cinc presents i a 0) 27,7 % i 8–10 %.
- **Pressupost propi (1 % del segment), GB − taxa per model i edat**, IC per bootstrap per disc: net estricte +5,9 / +6,6 / +6,1 punts (GB 7,3 / 7,9 / 7,3 %, taxa 1,4 / 1,3 / 1,1 %, com l'atzar); el RF encara una mica més (11,6 / 8,6 / 8,1 %); la logística no es distingeix de la taxa. Net amb absents: GB +14,9 / +8,4 / +5,5 (part ve de l'absència, que identifica el fabricant). Marcat: +21 a +33.
- **Pressupost global de l'1 %:** cap disc net estricte a L és avisat pel GB ni pel RF (0 %). Fallades netes (cap comptador > 0 el dia de la fallada; 329 / 1.399 / 2.764 files positives): GB 10,0 / 6,4 / 4,5 %, la resta ≤ 2,8 %.
- La versió laxa del desenvolupament (`ladder_e2.csv`, net = cap comptador > 0, absents com a 0) donava GB 0,26 contra 0,16 de la taxa: la diferència amb l'estricta ve sobretot dels discs amb absents.
- **Conclusió Q0:** el model és sobretot la regla de Backblaze amb millor ordenació (G2+G3 +28 a +34 punts a E1, la resta ≤ 2,7; 75–88 % del SHAP a les alertes) i serveix per prioritzar discs marcats. Hi ha anticipació real però petita en discs nets estrictes, només aprofitable amb un pressupost separat. El guany dels comptadors es manté a 30–60 dies.

## Validació i E6 (`notebooks/03_cross_validation.py`, `scripts/validation_e6.py`, 5-12-2026)

El notebook mostra la partició (figura de dates, separació de 63 dies i tall d'etiquetes), els recomptes per horitzó i franja (files, discs, positius, desconegudes) a partir de les etiquetes de `oof_gb_b1` i `test_pred_gb_b1`, la taxa a 30 dies per data, E6 i la comparació CV contra test dels models finals. Amb `-- --write 1` desa `out/figures/validacio_*.png`.

**E6** (`uv run python -I scripts/validation_e6.py out/landmarks data out/e6 --jobs 8`, 6 min i uns 6 GB en local). Random forest (sqrt, fulla 100, 100 arbres, `max_samples` 0,3), y_30, mostra de desenvolupament amb totes les fallades i el 15 % dels discs negatius, 1 de cada 2 dates per disc per a les dues classes (901.306 files, 7.006 positives); el test es mostreja igual (444.066 files). Mètriques ponderades (1/π als negatius) perquè l'1 % sigui l'1 % del parc. `out/e6/` (CSV, JSON i log versionats).

| Esquema | recall@1 % | PR-AUC | ROC-AUC | Calibratge |
| --- | --- | --- | --- | --- |
| K-fold per fila | 0,546 ± 0,011 | 0,123 | 0,928 | 0,95 |
| OOB | 0,551 | 0,134 | 0,934 | 0,95 |
| `GroupKFold` per disc | 0,537 ± 0,023 | 0,122 | 0,912 | 0,97 |
| Test temporal | 0,609 | 0,138 | 0,917 | 1,25 |

- **La fuita per barrejar files del mateix disc és petita amb aquest model:** +0,9 / +1,4 punts de recall@1 % (dins de la desviació entre grups), +1,6 / +2,2 punts de ROC-AUC. Probablement perquè la fulla mínima de 100 no deixa memoritzar discs (com a molt 20 files per disc a la mostra). Amb fulles petites seria més gran (no provat). Es manté la validació per disc perquè és l'única que reprodueix discs no vistos.
- El test supera tots els esquemes de desenvolupament (composició, no fuita) i és on el calibratge es desvia (1,25), com als models finals.

## Fitxers de prediccions al test

Tots són a `out/test/` i no es versionen. Tenen una fila per disc i data de test (17 dimecres del 7-1 al 29-4-2026, 5.826.781 files, també les d'etiqueta desconeguda), en el mateix ordre i amb les claus `date` i `serial_number`. Les probabilitats són `float32`.

**Columnes comunes** (als tres fitxers de `test_eval.py`):

| Columna | Contingut |
| --- | --- |
| `date` | Data de referència L |
| `serial_number` | Disc |
| `new_drive` | `True` si el disc no apareix a cap data de desenvolupament |
| `y_7`, `y_30`, `y_60` | 1 si el disc falla dins de (L, L+t]; NaN si surt de les dades abans de L+t sense fallar (s'exclou d'aquell horitzó) |

**`test_pred_gb_b1.parquet`** (i `test_pred_rf_b1.parquet`, `test_pred_lr_b1.parquet`, amb les mateixes columnes). Model per franges sense calibrar:

| Columna | Contingut |
| --- | --- |
| `b_0_7`, `b_7_30`, `b_30_60` | Etiqueta de franja: 1 si falla dins de la franja havent arribat viu al començament; NaN si ja ha fallat abans o si l'etiqueta és desconeguda |
| `h_0_7`, `h_7_30`, `h_30_60` | Probabilitat condicional de cada franja (sense calibrar, corregida pel mostreig) |
| `cum_7`, `cum_30`, `cum_60` | Probabilitat acumulada de fallar abans de L+t, `1 − Π(1 − h)`. No baixa mai amb t |

**`test_pred_gb_a.parquet`** (i `test_pred_lr_a.parquet`): `p_7`, `p_30`, `p_60`, un model independent per horitzó. No es fa servir per a la presentació.

**`test_baselines.parquet`.** Regles simples (bloc 4) calculades als mateixos discs:

| Columna | Contingut |
| --- | --- |
| `R1_regla_backblaze` | Nombre dels cinc comptadors d'error (SMART 5, 187, 188, 197, 198) > 0 a L (0–5) |
| `R2_pujada_7d` | Nombre de comptadors amb `d7_*` > 0, és a dir, que han pujat la setmana anterior (0–5). La millor regla a tots els horitzons |
| `R3_suma_log1p` | Suma de `log1p` dels cinc comptadors |
| `Taxa_model_edat_7/30/60` | Taxa de fallada suavitzada per model i any d'edat, ajustada al desenvolupament |

A les regles, un comptador absent compta com a 0. Les regles tenen molts empats (el 92 % dels discs tenen R3 = 0), així que per fer grups de risc cal desempatar.

**`test_pred_calibrated.parquet`** (`notebooks/07_calibratge.py` amb `-- --write 1`). Mateixes files i ordre, sense `new_drive` ni etiquetes (s'uneix per `date` i `serial_number`):

| Columna | Contingut |
| --- | --- |
| `gb_h_0_7/7_30/30_60`, `gb_cum_7/30/60` | **Les que s'han de fer servir.** GB b1 amb Platt ajustat a les OOF del desenvolupament per franja i acumulada refeta. No fa servir cap dada del test |
| `gb_p_7/30/60` | GB formulació a, mateix Platt |
| `lr_p_*`, `lr_h_*`, `lr_cum_*` | El mateix per a la logística |
| `gb_tmp_h_*`, `gb_tmp_cum_*` | Sensibilitat descartada: Platt temporal amb ajust creuat entre gener–febrer i març–abril del test (sobrecorregeix) |
| `tmp_fit` | Bloc de dates amb què s'ha ajustat cada fila de `gb_tmp_*` |

El calibratge no canvia l'ordre dels discs: per fer grups de risc es pot fer servir `cum_*` o `gb_cum_*` indistintament. Per comparar probabilitats amb taxes observades, `gb_cum_*`, recordant que al test encara queda un excés (1,52 / 1,29 / 1,20 a tot el test, més alt al gener) que es presenta com a deriva.

## Separació entre entrenament i test

Implementada a `test_eval.py` (1-12-2026). De l'última data de desenvolupament (5-11-2025) a la primera de test (7-1-2026) hi ha 63 dies; del tall de les etiquetes (16-11-2025), 52, però cap fallada comptada a l'entrenament cau en una finestra d'etiqueta de test. El segment des del 21-1-2026 (66 dies des del tall) serveix també de sensibilitat per a les festes. Proposta original:

- **Ajuntar diversos trimestres** (per exemple, del primer al quart de 2025, més el primer de 2026 per completar les etiquetes). Així es tenen més fallades (unes 4.000 l'any en lloc de 945), horitzons de 60 dies per a totes les dates de referència i la possibilitat d'estudiar els canvis en el parc de discs.
- **Test separat en el temps:** dates de referència d'un període final (per exemple, novembre–desembre de 2025) que no es fan servir fins a l'avaluació final.
- **Separació de 60 dies** entre l'última data d'entrenament i la primera de test, perquè les etiquetes d'entrenament no vegin fallades del període de test.
- **k-fold només dins del període de desenvolupament**, amb `GroupKFold` per disc, per triar models i hiperparàmetres.
- Es pot donar un segon resultat amb només els discs nous al test, per a una avaluació més estricta.
- **Inferència:** bootstrap per disc sobre el test per obtenir intervals de confiança de les diferències de PR-AUC i del percentatge detectat amb l'1 % d'alertes entre models.
- Considerar dates de referència cada 2 setmanes per reduir la correlació entre files.
- Cal tractar els models de disc que no apareguin a l'entrenament (una categoria "desconegut" o agrupar per fabricant).

## Pendents

- [x] Descarregar i consolidar els sis trimestres (Q1 2025 – Q2 2026). Fet el 20-11-2026.
- [x] `consolidate.py`: taula de discs agregada per trimestre i esquema unificat a `build.py`.
- [x] Anàlisi preliminar de Nadal (1.5 bis del pla).
- [x] Decisió de Nadal confirmada (censura al 16-11-2025). 24-11-2026.
- [x] Taula de presència (`presence.py`). Fet el 22-11-2026.
- [x] `build.py` nou amb dates setmanals, `split`, grups G0–G3 i GO, canvis a 1, 7 i 30 dies. Fet el 22-11-2026.
- [x] Població a L: discs vistos en els 7 dies anteriors; `out/landmarks` regenerat el 24-11-2026.
- [x] Validació creuada de gradient boosting i logística al homelab (`cv_models.py`) i corba d'aprenentatge per a la decisió 9. Fet el 25-11-2026.
- [ ] Partició i mostra d'entrenament (#34): censura de festes en llegir, negatius per hash de disc, pesos.
- [ ] Adaptar `explore.py` i `model.py` al format nou (un fitxer per data).
- [ ] Es poden esborrar els zips de `data/zip/` (7,3 GB) si cal espai: es tornen a baixar en uns 6 minuts.
- [x] Ajustar els hiperparàmetres amb validació creuada dins del període de desenvolupament.
- [ ] Provar un model per franges de temps per evitar les corbes acumulades que baixen.
- [x] Executar `test_eval.py` al homelab. Fet l'1-12-2026.
- [x] Calibrar les probabilitats (Platt del desenvolupament). 1-12-2026.
- [x] E1 (escala de variables, `feature_ladder.py`): `out/ladder/`, 1-12-2026. Comptadors (G2+G3) afegeixen +33 punts de recall@1 % a 30 dies; la resta, a sobre dels comptadors, +1,4. Només G2+G3 amb GB supera R2 en +12,5. Als discs nets amb pressupost propi de l'1 %, GB 0,26 contra 0,16 de la taxa per model i edat. Pendent: definició estricta de disc net (cinc comptadors presents i a 0) i notebook `04_senyal.py`.
- [x] Random forest mínim (només b1, sqrt × fulla 100/1000), CV i test al homelab, 2-12-2026 (CV 93 min, test 29 min, pic 9,2 GB). One-SD: fulla 100, la vora de la graella. CV recall@1 % acumulat 0,647 / 0,545 / 0,483 (GB 0,645 / 0,546 / 0,484), calibrat a 0,98–0,99. Test: 0,667 / 0,614 / 0,554 (GB b1 0,651 / 0,617 / 0,556); GB − RF −1,5 punts a 7 dies (IC −3,0 a −0,1) i +0,3 / +0,3 a 30 / 60 (IC inclou 0). PR-AUC del GB més alta a tots els horitzons (+1,6 / +3,0 / +3,6 punts, IC exclou 0). Cap corba acumulada que baixi. Discs nous: igual que el GB. Es manté el GB b1; el RF confirma que el resultat no depèn del boosting. `oof_rf_b1.parquet` i `test_pred_rf_b1.parquet` copiats al local.
- [x] SHAP i permutació del GB b1 (`notebooks/08_interpretabilitat.py`, 1-12-2026). Reprodueix exactament `test_pred_gb_b1` (diferència 0). `shap.TreeExplainer` no tracta bé les particions categòriques de HistGradientBoosting: el notebook converteix els arbres (error de suma ~1e-15). Permutació per grups (caiguda de recall@1 %, franges 0–7 / 7–30 / 30–60): G2 22 / 20 / 25 punts, G3 20 / 16 / 17, G0 6 / 10 / 5, GO i G1 ≤ 6. A les alertes, G2+G3 aporten el 75 / 82 / 88 % de la pujada del logit; les alertes netes (18 / 4 / 1 %) són gairebé totes falsos positius. Els models es desen a `out/models/` (no versionat).
- [x] Execució final del notebook 08 al homelab (permutació amb el 5 % dels discs i 15 variables), 2-12-2026, 11 min. CSV a `out/interpretabilitat/` i figures `out/figures/interp_*.png` versionats; l'HTML (2,4 MB) no. Permutació per grups, caiguda de recall@1 % (0–7 / 7–30 / 30–60): G2 22 / 19 / 26 punts, G3 20 / 15 / 16, G0 6 / 9 / 6, GO 6 / 3 / 2, G1 1 / 3 / 2. Variable individual més important a 0–7: SMART 197 (10 punts). Les proporcions de SHAP a les alertes no canvien (75 / 82 / 88 %; netes 18 / 4 / 1 %).
- [x] Notebook `03_cross_validation.py` (abans `02_validacio.py`) (partició, recomptes, E6 i CV contra test) i `scripts/validation_e6.py`, 5-12-2026. Vegeu la secció de validació.
- [x] E5: simulació d'alertes, cost, antelació i classes d'urgència (`notebooks/05_aplicacio.py`), 5-12-2026. Vegeu la secció d'aplicació.
- [x] Notebook `04_senyal.py` (E1, E2, SHAP i l'arbre del Sergi) i E2 amb la definició estricta de disc net, al test. 5-12-2026. Vegeu la secció de senyal.
- [x] Actualitzar Vikunja (CV, test, calibratge, bootstrap, E1, SHAP). 5-12-2026.
- [x] Kaplan-Meier amb les prediccions del GB b1 al test (Sergi, 2-12; notebook arreglat i reanomenat a `09_kaplan_meier.py` el 5-12). Vegeu la secció de Kaplan-Meier.
