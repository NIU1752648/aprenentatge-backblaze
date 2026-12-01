# Revisió de `scripts/kaplan_meier.py` (commit 3c3f41e)

Revisió del 1-12-2026. La idea és bona i el càlcul de Kaplan-Meier és correcte: els discs en risc a cada dia, la censura per `last_seen` i el tall a 174 dies estan ben fets. A més, fer-ho sobre la data del 7-1-2026, que és de test, encaixa bé amb la part d'aplicació. A sota hi ha què cal canviar, separat entre el que es pot fer ja i el que depèn de l'script d'avaluació al test que estem fent.

## Es pot fer ja

### 1. Desempat de la puntuació

El 91,8 % dels discs de la data del 7-1-2026 tenen R3 = 0. Amb `rank(pct=True, method="average")` tots reben el percentil 45,9 i van a «la resta». Conseqüències:

- El grup «de l'1 % al 10 %» és en realitat de l'1 % al 8,2 % (23.838 discs en lloc d'uns 34.000).
- Els grups «0,1–1 %» i «1–10 %» surten gairebé iguals: 98,99 % i 98,73 % de vius als 60 dies, amb l'ordre invertit. R3 no distingeix res dins dels discs amb errors.

Què cal fer: desempatar dins de `assign_risk_groups`, per exemple ordenant abans amb una permutació aleatòria de llavor fixa (`np.random.default_rng(0)`) i fent servir `rank(method="first")`. Que la mida de cada grup surti exactament 0,1 %, 0,9 %, 9 % i 90 %. Amb les probabilitats del model gairebé no hi haurà empats, però el desempat s'ha de fer igualment.

### 2. Regles del repo (AGENTS.md)

- **Camins per argument:** ara són fixos (`base_dir / "out/landmarks"`, `data/drives.parquet`, `out/figures`). Cal passar-los amb `argparse` (landmarks, drives, directori de sortida, data de referència, data final) i executar amb `uv run python -I scripts/kaplan_meier.py ...`.
- **No triar una altra data en silenci:** si no existeix `L=2026-01-07.parquet`, ara agafa el primer landmark, que és una data de desenvolupament. Ha de fallar amb un error.
- **Comentaris, docstrings i noms en anglès.** Les etiquetes de les figures i els CSV de resultats es poden quedar en català.
- **Script o notebook:** és anàlisi amb figures que llegeix sortides ja processades, així que segons AGENTS.md hauria d'anar a un notebook de marimo (`notebooks/06_kaplan_meier.py`, per exemple). Les funcions (`kaplan_meier_curve`, `assign_risk_groups`...) es poden quedar en un mòdul i importar-les des del notebook.
- **Actualitzar `context_processament.md`** al mateix commit: què fa, quines entrades fa servir i el resum de resultats.

### 3. R3 igual que a `baselines.py`

Aquí es fa `fillna(0)` abans del `log1p`, i a `baselines.py` no, de manera que allà un disc amb algun comptador absent té NaN. Les dues versions han de donar el mateix. Millor importar la funció de `baselines.py` (o moure-la a un lloc comú) que no pas tornar-la a escriure.

### 4. Reserves al text i a la figura

- **Festes:** les etiquetes de gener miren cap al gener–febrer, quan es registren un 20 % menys de fallades (vegeu `context_processament.md`, «Revisió amb tot el període»). Les corbes de la data del 7-1-2026 surten amb una mica més de supervivència.
- **Censura que pot dependre del risc:** del 5 a l'11-1-2026 surten unes 4.640 sortides sense fallar, unes sis vegades el nivell de la tardor. Aquí compten com a censura. Si són discs deteriorats que no es van retirar per festes, la censura no és independent del risc i el grup de risc alt surt amb més supervivència de la real. Cal dir-ho com a limitació, i comptar quants dels discs censurats d'aquella setmana són al grup del 0,1 % o de l'1 %.
- **Sensibilitat:** repetir les corbes amb una data de referència de febrer (per exemple, la primera de febrer de 2026) i comprovar que la conclusió no canvia.

## Depèn de l'script d'avaluació al test

Estem escrivint `scripts/test_eval.py`, que entrena les configuracions triades a la validació creuada amb tot el període de desenvolupament i desa les prediccions de les dates de test en parquet. Quan estigui executat:

1. **Substituir R3 per la probabilitat del model** com a puntuació principal. Model recomanat: el gradient boosting per franges (formulació b1), perquè dona corbes acumulades que no baixen.
   - Fitxer: `out/test/test_pred_gb_b1.parquet` (no es versiona; es genera al homelab amb `uv run python -I scripts/test_eval.py out/landmarks data out/cv out/test --jobs 4`).
   - Columnes: `date`, `serial_number`, `new_drive`, les etiquetes `y_7`, `y_30`, `y_60` i les de franja, la probabilitat de cada franja (`h_0_7`, `h_7_30`, `h_30_60`) i la probabilitat acumulada `cum_7`, `cum_30`, `cum_60`.
   - Per agrupar, fer servir `cum_60` (o `cum_30`, si l'aplicació es planteja a 30 dies), filtrant `date == 2026-01-07`.
   - Les regles simples al mateix test són a `out/test/test_baselines.parquet` (mateixes claus `date` i `serial_number`), així que no cal tornar a calcular R3.
2. **Deixar R3 com a comparació:** dues figures (o una amb dos panells) amb els mateixos grups segons el model i segons R3. El missatge per a l'aplicació és quant més separa les corbes el model que la regla simple. Compte: a la validació creuada, R3 detecta menys fallades que R1 amb l'1 % d'alertes (0,17 contra 0,39 a 7 dies), tot i que ordena els discs amb més detall. Probablement és perquè alguns comptadors amb valors bruts enormes (com SMART 188) pugen discs que no fallen. Si es vol una regla simple de comparació, potser R1 o R2 (pujada en 7 dies, la millor de les tres) són més justes.
3. **Probabilitats calibrades:** al test el model preveu més fallades de les que s'observen (al 7-1, 2,10 / 1,90 / 1,65 vegades a 7 / 30 / 60 dies). Per a la comparació amb la supervivència prevista, fer servir `out/test/test_pred_calibrated.parquet`, columnes `gb_cum_7`, `gb_cum_30`, `gb_cum_60` (Platt ajustat al desenvolupament; al 7-1 queda a 1,81 / 1,65 / 1,48), i mostrar també la corba sense calibrar. L'excés que queda és deriva del gener (poques fallades registrades), no un error, i s'ha de dir així. Com a sensibilitat, repetir-ho amb la data de l'1-4-2026, on el model està gairebé calibrat (1,05–1,1 a 30–60 dies). Per agrupar per risc no cal calibrar: el calibratge no canvia l'ordre.
4. **Comparar amb la predicció:** a cada grup, posar al costat de la Kaplan-Meier observada la supervivència mitjana que preveu el model a 7, 30 i 60 dies (1 − probabilitat acumulada). És una comprovació de calibratge visual per grup de risc.
5. Si es fa la prova de sensibilitat sense les dues primeres dates de test, fer servir la mateixa data de febrer del punt 4 de dalt.

## Resum de prioritats

1. Desempat i camins per argument (ràpid, ja).
2. R3 compartit amb `baselines.py` i reserves al text (ja).
3. Passar-ho a notebook (ja, o junt amb el punt 4).
4. Prediccions del GB b1 al test com a puntuació, amb R3 com a comparació (quan tinguem la sortida de `test_eval.py`).
