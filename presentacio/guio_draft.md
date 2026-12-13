# Guió de la presentació (esborrany)

Versió del 12-12-2026, adaptada al draft de diapositives «Predir i actuar abans de la fallada (3).pdf» (14 diapositives). Totes les xifres surten del test (`out/test/`, `out/aplicacio/`, `out/kaplan_meier_*`, `out/interpretabilitat/`).

**Temps:** entre 6:30 i 6:50 recitant a ritme normal (unes 910 paraules: 485 a la part 1 i 422 a la part 2), per tenir marge dins dels 8 minuts. Proposta de repartiment: la **part 1** va de la diapositiva 1 a la 9 (context, dades, split, models i mètrica) i la **part 2** de la 10 a la 14 (resultats, Q0–Q3 i tancament). Ho ajustem a l'assaig.

| Diapo | Contingut | Temps |
| --- | --- | --- |
| 1 | Títol | 0:05 |
| 3 | Pregunta i dataset | 0:40 |
| 4 | Comptadors SMART, grups de risc i franges | 0:50 |
| 5 | Referències R1–R3 | 0:20 |
| 6 | Separació train-test i validació creuada | 0:50 |
| 8 | Models | 0:15 |
| 9 | Mètriques | 0:25 |
| **Part 1** | | **3:25** |
| 10 | Resultats i intervals (Q1) | 1:00 |
| 11 | Interpretabilitat (Q0) | 0:35 |
| 12 | Kaplan-Meier (Q2) | 0:35 |
| 13 | Aplicació (Q3) | 0:45 |
| 14 | Tancament | 0:20 |
| **Part 2** | | **3:15** |

Les diapositives 2 i 7 són portades de secció: s'hi passa sense dir res.

---

## Part 1

### 1 · Títol (0:05)

Bon dia. El nostre treball va de predir quan fallarà un disc dur i de què fer-ne.

### 3 · Pregunta i dataset (0:40)

La pregunta és aquesta: a partir de l'estat SMART d'un disc avui, quina probabilitat té de fallar en els propers 7, 30 o 60 dies, quina esperança de vida li podem donar, i com ho fem servir per decidir quins discs canviem i quan.

Les dades són de Backblaze, que publica cada dia l'estat de tots els seus discs. N'hem agafat sis trimestres, de gener del 2025 a juny del 2026: unes 372.000 unitats i unes 6.900 fallades. Cada setmana fem una foto del parc, d'uns 350.000 discs, i en cada horitzó en falla un 0,1 % o menys.

### 4 · Comptadors SMART, grups de risc i franges (0:50)

Primer, un avís important: Backblaze decideix que un disc ha fallat mirant, en part, aquests cinc comptadors SMART d'error, i el model també els fa servir. O sigui, aprèn en part la regla de qui posa l'etiqueta. Hi tornarem.

Per actuar, agruparem els discs per risc: el 0,1 % més alt és risc crític, fins a l'1 % alt, fins al 10 % moderat, i la resta.

I per construir l'objectiu partim el temps en tres franges: de 0 a 7, de 7 a 30 i de 30 a 60 dies. Cada model dona la probabilitat de fallar dins la franja si el disc hi arriba viu, i combinant-les tenim la probabilitat acumulada, que així no baixa mai quan allarguem l'horitzó.

### 5 · Referències (0:20)

Per saber si el model aporta alguna cosa, el comparem amb tres regles sense aprenentatge: algun comptador més gran que zero, algun que ha pujat l'última setmana, i l'historial d'errors. La millor, R2, ja troba la meitat de les fallades a 7 dies. Aquest és el llistó.

### 6 · Separació train-test (0:50)

Per no enganyar-nos, separem en el temps. Les 40 primeres setmanes són per entrenar. Després deixem 8 setmanes de separació, perquè les etiquetes, que miren 60 dies endavant, no vegin el test. I les 17 últimes, de gener a abril del 2026, són el test, que no hem tocat fins al final.

Aquí baix es veu que per Nadal les fallades registrades cauen més de la meitat, però els comptadors d'error no. Un disc no sap quin dia és; el tècnic que el retira, sí. Per això tallem les etiquetes d'entrenament abans de festes.

I la validació creuada és per disc, amb tres grups, perquè un mateix disc surt a unes 40 setmanes gairebé iguals.

### 8 · Models (0:15)

Hem entrenat regressió logística, random forest i gradient boosting. Els hiperparàmetres surten de la validació creuada. Entrenem amb totes les fallades i un 15 % dels discs sans, i després corregim les probabilitats.

### 9 · Mètriques (0:25)

L'accuracy no serveix: dient que no falla cap disc, encertem el 99,9 %. El que vol saber l'empresa és: si cada setmana només puc revisar l'1 % dels discs, els de més risc, quantes fallades hi són? Aquesta és la mètrica principal. I al costat mirem quants dels discs avisats fallen de veritat.

---

## Part 2

### 10 · Resultats i intervals (Q1) (1:00)

Al test, avisant només l'1 % dels discs, el gradient boosting troba el 65 % de les fallades a 7 dies, el 62 % a 30 i el 56 % a 60. R2 es queda en el 50, el 45 i el 40 %. Tots els models superen la referència.

Els intervals de confiança els fem amb bootstrap per disc, perquè les files d'un mateix disc estan correlacionades. A 30 dies, el gradient boosting supera R2 en 17 punts i la logística en 5, i cap interval inclou el zero. Amb el random forest, en canvi, el zero hi és: no els podem distingir. Ens quedem el gradient boosting perquè té més PR-AUC i, en el nostre cas, s'entrena més ràpid.

I la probabilitat? Al test el model preveu més fallades de les que hi ha, sobretot al gener. O sigui: podem donar una probabilitat, però el que és fiable de veritat és l'ordre.

### 11 · Interpretabilitat (Q0) (0:35)

Què ha après el model? Amb valors SHAP mirem quant aporta cada grup de variables. Si mirem tot el parc, el que més pesa és el model i l'edat del disc. Però als discs que fallen, els cinc comptadors d'error, i sobretot com canvien, en fan uns tres quarts. O sigui, el model és sobretot la regla de Backblaze, però molt ben ordenada: per això supera R2.

### 12 · Esperança per grups de risc (Q2) (0:35)

Esperança: per disc no la podem donar amb garanties, però per grup sí. Agafem la primera setmana del test i seguim els grups gairebé sis mesos amb Kaplan-Meier. Del grup crític, 340 discs, als dos mesos en queda viu el 61 %, i al final de juny el 31 %. Del grup alt, el 78 %, i a la resta del parc gairebé tots. Els grups queden molt ben separats.

### 13 · Aplicació (Q3) (0:45)

L'aplicació: cada setmana es revisen els discs amb més risc. Quants, depèn de quant costa una fallada no avisada respecte de canviar un disc. Si costa 20 vegades més, convé avisar un 0,3 % del parc, unes 1.000 alertes per setmana, i estalviem un 32 % respecte de no fer res; amb R2, un 14 %. N'hi ha prou d'avisar quan la probabilitat passa d'1 dividit pel cost. I quan avisem, falten de mediana 30 dies per a la fallada, però el model sap millor quins discs fallaran que quan.

### 14 · Tancament (0:20)

En resum: probabilitat, sí, però l'ordre és més fiable que el número. Esperança, per grups de risc. Quins i quan: una revisió setmanal amb un pressupost que surt del cost. I el límit: el model aprèn quan Backblaze retira un disc, no quan es trenca. Moltes gràcies.

---

## Comentaris sobre el draft de diapositives

**Errors de contingut:**

- **Diapo 10, «No podem dir que GB i RF tinguin el mateix rendiment (0 inclòs a l'IC)».** És al revés: si el zero és dins l'interval, el que no podem dir és que siguin **diferents**. Proposta: «No podem distingir GB i RF (0 inclòs a l'IC)».
- **Diapo 10, intervals:** són els de 30 dies, però la figura no ho diu. Afegir «a 30 dies» al títol (a 7 dies el RF queda 1,5 punts per sobre, IC [−3,0, −0,1]).
- **Diapo 10, «Gradient Boosting és la millor opció a mitjà/llarg termini»:** amb el RF empata. Text decidit: «A 30 i 60 dies, GB i RF empaten en la nostra mètrica, però el GB té més PR-AUC i, en el nostre cas, s'entrena més ràpid».
- **Diapo 11:** la figura és el SHAP per grups sobre tot el test i sobre els discs que fallen. Ho he posat així al guió, en lloc de la permutació i del «75–88 % a les alertes» d'abans.

**Falta:**

- **Diapo 13 (aplicació)** encara és buida. Proposta: la corba d'estalvi d'`out/figures/aplicacio_*.png`, amb ρ = 20 → 0,3 % d'alertes i un estalvi del 32 % (R2 14 %).
- **No hi ha diapositiva de conclusions.** Al guió, el resum va sobre la de «Moltes gràcies». Si hi ha temps, una taula de quatre files (probabilitat, esperança, quins i quan, límit) abans de la 14.

**Faltes d'ortografia:**

- Diapo 1: «Aprenentage» → «Aprenentatge»; «ANÀLISI DE DISC DURS» → «DISCS DURS».
- Diapo 3: «Reports semanals» → «setmanals».
- Diapo 4: «Ris Alt» → «Risc alt».
- Diapo 9: «MATRIU CONFUSSIÓ» → «MATRIU DE CONFUSIÓ».
- Diapo 10: «0 inclos» → «0 inclòs».

## Xifres i d'on surten

| Xifra | Font |
| --- | --- |
| 372.456 discs, 6.861 fallades, 65 dimecres (40 / 8 / 17) | `context_processament.md` |
| Detecció a l'1 %: GB b1 0,651 / 0,617 / 0,556; LR 0,624 / 0,571 / 0,505; RF 0,667 / 0,614 / 0,554; R2 0,495 / 0,449 / 0,397 | `out/test/test_bootstrap_ci.csv` |
| A 30 dies: GB − R2 +16,8 [15,2, 18,4]; GB − LR +4,7 [3,4, 5,9]; GB − RF +0,3 [−0,6, 1,2] | `test_bootstrap_ci.csv` (b1) |
| PR-AUC a 30 dies: GB − RF +3,0 [2,0, 3,9] | `test_bootstrap_ci.csv` (b1) |
| Precisió del GB a l'1 %: 1,8 / 7,8 / 14,0 % | `context_processament.md` |
| SHAP als discs que fallen: comptadors (valor + canvis) 73 / 69 / 74 %; a tot el test, model i edat 29 / 33 / 37 % | figura de la diapo 11 |
| KM: crític 61,1 % viu a 60 d, 31,2 % a 174 d; alt 94,8 / 83,7 / 78,4 %; resta 99,78 % | `09_kaplan_meier.py` |
| ρ = 20: k = 0,32 % (1.072 alertes), estalvi 32,3 % (R2 13,9 %); antelació mediana 30 dies al 0,1 % | `08_aplicacio.py` |

## Preguntes probables (resposta curta)

| Pregunta | Resposta |
| --- | --- |
| Per què no l'accuracy? | Fallen un 0,1 % dels discs: dir que cap falla dona un 99,9 % |
| Per què separeu per disc? | Un disc surt a unes 40 setmanes gairebé iguals; si està als dos costats, el model el reconeix en lloc de generalitzar |
| El model no aprèn només la regla de Backblaze? | En bona part sí, però l'ordena molt millor (+17 punts sobre R2). En discs sense cap error hi ha una mica de senyal (8 % de les fallades amb l'1 % d'alertes, contra l'1 % per atzar) |
| Per què una precisió del 8 % és útil? | Avisar un disc costa molt menys que una fallada no avisada; amb ρ = 20 ja estalviem un 32 % |
| Per què el test va millor que la validació? | Pels discs del test, no pel model: hi ha més fallades amb errors previs (76 % contra 69 %), que són les fàcils. L'ordre entre models es manté |
| Per què l'1 %? | És la convenció per comparar models. A la pràctica, el nombre d'alertes surt del cost (p > 1/ρ) |
| Per què no doneu una esperança per disc? | Les probabilitats al test estan desplaçades i el grup crític està sobreestimat. Per grups, l'ordre és clar. Per disc, caldria un model de supervivència (Cox), que queda com a treball futur |
| Què passa amb el random forest a 7 dies? | Hi queda 1,5 punts per sobre (IC −3,0 a −0,1). A 30 i 60 dies empaten, i el GB té millor PR-AUC a tots els horitzons |
| Si a tot el test el que més pesa és el model i l'edat, no contradiu la regla? | No: a la majoria de discs no passa res i el model i l'edat ajusten el risc de base. On el model decideix, als discs que fallen, manen els comptadors |

## Punts clau

Per ratllar el que no expliquem. La columna «Al guió» diu si ara mateix surt al text: els «no» són punts que he tret per temps i que es poden recuperar o deixar per a les preguntes.

| # | Diapo | Punt | Detall | Al guió |
| --- | --- | --- | --- | --- |
| 1 | 3 | La pregunta en tres parts | Probabilitat a 7 / 30 / 60 dies, esperança, quins i quan | sí |
| 2 | 3 | Dades | Backblaze, 6 trimestres, 372.000 discs, 6.900 fallades | sí |
| 3 | 3 | Foto setmanal | Un dimecres per setmana, ~350.000 discs | sí |
| 4 | 3 | Classes desequilibrades | Falla un 0,1 % o menys per horitzó | sí |
| 5 | 4 | Avís de l'etiqueta | Backblaze declara fallades mirant SMART 5, 187, 188, 197 i 198 | sí |
| 6 | 4 | Grups de risc | Crític 0,1 %, alt 0,1–1 %, moderat 1–10 %, resta | sí |
| 7 | 4 | Model per franges | 0–7, 7–30, 30–60; probabilitat condicional a arribar viu | sí |
| 8 | 4 | Probabilitat acumulada que no baixa | Amb models separats, un 6 % dels discs tenien una corba que baixava | mig (sense el 6 %) |
| 9 | 5 | Regles R1, R2, R3 | Comptador > 0, pujada en 7 dies, historial | sí |
| 10 | 5 | R2 com a llistó | Troba la meitat de les fallades a 7 dies amb l'1 % | sí |
| 11 | 6 | Test separat en el temps | 40 setmanes d'entrenament, 8 de separació, 17 de test | sí |
| 12 | 6 | Per què la separació | Les etiquetes miren 60 dies endavant | sí |
| 13 | 6 | Nadal | Les fallades cauen més de la meitat; els comptadors no. Tall al 16-11 | sí |
| 14 | 6 | Validació per disc | GroupKFold, K = 3; ~40 setmanes per disc | sí |
| 15 | 8 | Tres models | Logística, random forest, gradient boosting | sí |
| 16 | 8 | Hiperparàmetres | Validació creuada, regla d'una desviació estàndard | mig (sense la regla) |
| 17 | 8 | Mostreig de negatius | 15 % dels discs sans, correcció de probabilitats | sí |
| 18 | 9 | Per què no l'accuracy | 99,9 % dient que no falla res | sí |
| 19 | 9 | Detecció amb l'1 % | Mètrica principal, lligada al pressupost | sí |
| 20 | 9 | Precisió | % dels avisats que fallen dins l'horitzó | sí |
| 21 | 9 | Matriu de confusió | TP, FP, FN, TN aplicats a alertes | no |
| 22 | 10 | Resultats del GB | 65 / 62 / 56 % contra R2 50 / 45 / 40 % | sí |
| 23 | 10 | Precisió del GB | 1,8 / 7,8 / 14 % dels avisats fallen | no |
| 24 | 10 | Bootstrap per disc | Files d'un disc correlacionades | sí |
| 25 | 10 | GB contra R2 i logística (30 dies) | +17 i +5 punts, cap IC inclou el 0 | sí |
| 26 | 10 | GB contra RF | Empat a 30 i 60 dies; RF +1,5 a 7 dies; GB millor PR-AUC | mig (sense els 7 dies) |
| 27 | 10 | Calibratge (Q1) | Sobreestima al test, sobretot al gener; l'ordre és el fiable | sí |
| 28 | 10 | Platt | Corregeix en part (ràtio 1,52 / 1,29 / 1,20) | no |
| 29 | 10 | Test millor que la validació | Per composició: més fallades amb errors previs | no |
| 30 | 11 | SHAP a tot el test (Q0) | Pesa més el model i l'edat del disc | sí |
| 31 | 11 | SHAP als discs que fallen | Comptadors, sobretot els canvis, uns tres quarts | sí |
| 32 | 11 | El model és la regla ben ordenada | Per això supera R2 | sí |
| 33 | 11 | Discs sense errors | 8 % contra 1 % per atzar | no |
| 34 | 11 | Permutació | Treure els comptadors fa caure la detecció uns 20 punts | no |
| 35 | 12 | Esperança per grups (Q2) | No per disc; Kaplan-Meier des del 7-1-2026 | sí |
| 36 | 12 | Fórmula de Kaplan-Meier | S(t) = Π(1 − d/n) | no |
| 37 | 12 | Supervivència per grup | Crític 61 % a 60 dies, 31 % a 174; alt 78 %; resta ~100 % | sí |
| 38 | 12 | Sobreestimació del grup crític | Prevista més alta que l'observada | no |
| 39 | 13 | Revisió setmanal (Q3) | Els discs amb més risc cada setmana | sí |
| 40 | 13 | Pressupost segons el cost | ρ = 20: 0,3 %, ~1.000 alertes, estalvi 32 % (R2 14 %) | sí |
| 41 | 13 | Altres costos | ρ = 5: 9 %; ρ = 100: 53 % | no |
| 42 | 13 | Regla p > 1/ρ | Funciona amb les probabilitats calibrades | sí |
| 43 | 13 | Antelació | Mediana de 30 dies; sap més quins que quan | sí |
| 44 | 13 | Classes d'urgència | Urgent / programar / vigilar; el «quan» és feble | no |
| 45 | 14 | Resum per pregunta | Probabilitat, esperança, quins i quan | sí |
| 46 | 14 | Límit principal | Aprèn quan Backblaze retira, no quan es trenca | sí |
| 47 | 14 | Treball futur | Cox o survival forest | no |
