# História kontrol projektu

Projekt sme priebežne kontrolovali a opravovali, pri kontrole sme si pomáhali aj AI. Tu je, čo sme po jednotlivých
kontrolách opravili (najnovšie hore).

## Verzia na učenie (v8)

| čo | zmena |
|---|---|
| komentár pri každom príkaze | `# 🎓` / `// 🎓` pri všetkých 810 príkazoch v notebookoch, `00_preklad_csv.py`, `build_model.py` a `logic.js` |
| kód vedľa vysvetlenia | `na_citanie/*_vedla_seba.pdf` (a HTML): vľavo pôvodný kód, vpravo vysvetlenie riadku |
| kód | **bez zmeny** – overené rovnako ako vo v7 |

## Verzia na učenie (v7)

| čo | zmena |
|---|---|
| vysvetlivky pre začiatočníka | 🎓 bloky v notebookoch a 🎓 komentáre v kóde (notebooky, `00_preklad_csv.py`, `build_model.py`, `logic.js`, `page.html`) |
| sprievodca | `NA_UCENIE.md` – veľký obraz, ťahák Python/pandas/numpy/scikit-learn, slovník štatistiky a ML, prečo rozhodnutia, otázky na obhajobu |
| na čítanie | `na_citanie/` – notebooky s vysvetlivkami a výstupmi ako PDF a HTML |
| kód | **bez zmeny** – overené automaticky (po odstránení 🎓 komentárov zostane pôvodný kód; okomentovaný `logic.js` dáva rovnaké výsledky). `index.html` a výstupy notebookov sú pôvodné |

## Po štvrtej kontrole

| pripomienka | zmena |
|---|---|
| záver „história k trhu nič nepridáva“ nebol otestovaný – test ukázal opak | párový bootstrap v časti 9: model s históriou aj kurzami je lepší ako model len z kurzov aj ako samotný trh (všetky 95 % intervaly nad nulou); záver v časti 9, v Závere aj v README prepísaný na „malá, ale štatisticky preukázateľná informácia“ |
| „prečo je HGB lepší ako LR – nevieme“ | zmerané na validácii (časť 6): LR naučená na celom tréningu sa takmer nezlepší, HGB áno; HGB − LR +1,5 p. b. [+0,8; +2,1]; v časti 4 spresnené, že modely sa nelíšia len v % víťazov |
| bug: `horse_no_rel` > 1 v 5 777 riadkoch | počíta sa z poradia čísla medzi štartujúcimi koňmi (max 1,0); 02 a 03 spustené nanovo, všetky čísla v textoch aktualizované, apka znova zostavená (aj online) |
| argument s VIF bol nekonzistentný | VIF premenných modelu v 03 (8 z 38 nad 10 – pre predikciu to nevadí); `horse_no` a `bracket` vyradené ako duplikát, nie kvôli VIF; v 02 graf % výhier podľa decilov vytvorených premenných |
| drobné nepravdy v texte | EDA: 44 riadkov bez váhy koňa zostáva a dopĺňa ich imputer; dve definície favorita (líšia sa v 117 dostihoch); presnejší popis Naive Bayes; argument proti `class_weight` = poradie koní, nie log loss; poznámka, že kurzy v dátach sú konečné |
| baseline log loss ignoroval počet koní | pridaný baseline 1/počet koní a je hlavnou nulou: zlepšenie 12,2 % (predtým uvádzaných 12,6 % bolo oproti „len podielu tried“) |
| súčet P(1.) v dostihu nebol 1 | normalizácia v dostihu (Sinkhorn), rozhodnutá na validácii (log loss 0,6471 → 0,6444); na teste 0,6626 → 0,6598 |
| README | história kontrol presunutá do tohto súboru, miesto pre mená autorov, náhradný príkaz na inštaláciu knižníc |

## Po tretej kontrole

| pripomienka | zmena |
|---|---|
| návod na spustenie mal zlé cesty | `data_en/` a `jra_features.pkl` sú v priečinku `notebooky/`, príkazy opravené; pribudli `requirements.txt` a kontrolné čísla |
| apka pri 3 koňoch nenormalizovala šance | normalizácia už od 3 koní (`>= 3`); apka znova zostavená, opravená aj online verzia |
| VIF v 01 nevznikol zo zobrazeného kódu | v pôvodnom prostredí chýbala knižnica statsmodels a VIF počítala náhradná funkcia (preto riadok const = 1,00). Teraz sa VIF počíta priamo v bunke podľa definície – `LinearRegression` zo scikit-learn, VIF = 1 / (1 − R²). Hodnoty premenných vyšli rovnaké, riadok const v tabuľke už nie je a statsmodels projekt nepotrebuje |
| „test sme použili raz“ | presnejšie: test sa nepoužil na žiadne rozhodnutie, okrem vyhodnotenia sú na ňom len doplnkové analýzy (časti 8–11) |
| „377 stromov“ | počet kôl boostingu × 4 stromy (1 na triedu) – vo výpise aj v texte |
| zdôvodnenie priemeru z 1986–1989 | únik dát vzniká len cez hranicu tréning → validácia/test, takže hlavnému modelu by stačil priemer z tréningu (rovnako ako imputeru); roky 1986–1989 potrebuje stroj času (dostihy 1991–1993) |
| legenda zakrývala stĺpec | legenda hore v strede (vľavo dole by zakryla stĺpec dirt box 1, na ktorý sa odvoláva text) |
| `00_preklad_csv.py` nebol v PDF | `pdf/00_preklad_csv.pdf` – celý kód a výstup behu |
| – | celý projekt spustený nanovo (00 → 01 → 02 → 03) |

## Po druhej kontrole

| pripomienka | zmena |
|---|---|
| vysvetlenie vyššieho log loss na teste bolo naopak | opravené v časti 7: v teste je menej koní na dostih (13,9 vs. 14,4 vo validácii), triedy 1.–3. tvoria 21,5 % vs. 20,8 %, náhodný tip 7,6 % vs. 7,2 % |
| F1 porovnané len s „vždy 4.+“ | doplnené referencie z validácie: náhodné poradie 0,25, poradie podľa kurzov 0,377 |
| „model + kurzy je lepší ako trh“ | vtedy zmiernené na „zmysluplný rozdiel sme nepozorovali“ bez testu – po štvrtej kontrole test doplnený (pozri vyššie) |
| nepresné vysvetlenie vyhladenia úspešností | komentár v 02 aj README: odchýlka K · (priemer − skutočná úspešnosť) / (štarty + K) klesá s počtom štartov k nule; K zvolené ručne |
| EDA: nevidno všetky premenné, graf boxu nečitateľný | `df.head(3).T` – zobrazí všetkých 70 premenných; graf boxu kreslí odchýlku od očakávania v %; os favoritov s celými číslami |
| drobnosti | pri showcase poznámka k šanci na top 3; pri stroji času vysvetlené, prečo používa aj roky 1986–1989; opravený komentár k `drop_first` |

## Po prvej kontrole

| pripomienka | zmena |
|---|---|
| 1. chýba spustený kód v PDF | notebooky spustené nanovo, `.ipynb` s výstupmi + PDF v `pdf/` |
| 2. test sa použil na rozhodovanie | porovnanie A/B/C (nevyvážené triedy) presunuté na validáciu; Sinkhorn a maďarský algoritmus z notebooku odstránené; test sa používa len v časti 7 a ďalej (vyhodnotenie, nie rozhodovanie) |
| 3. HGB useknutý na 100 kolách | všade `max_iter=1000` + early stopping, výpis `n_iter_` |
| 4. ladenie nič neprinieslo | povedané otvorene; grid zjednodušený na learning_rate × max_leaf_nodes; `refit=False`; finálny model pretrénovaný na 1990–2017 |
| 5. chýba neistota, voľba LR | 95 % intervaly pre % víťazov, párový bootstrap HGB vs. LR; LR zdôvodnená ako lineárny referenčný model |
| 6. multikolinearita | `horse_no` vyradené (zostáva `horse_no_rel`); dôležitosť sa počíta po **rodinách** premenných; koeficienty LR sa neinterpretujú |
| 7. nepodložené tvrdenia | efekt boxu prepočítaný ako index očistený o počet koní; „poradie rovnaké“ overené; zranenie označené ako hypotéza; kalibrácia aj pre top 3 s počtami v košoch |
| 8. referenčné hodnoty | baseline log loss, náhodné poradie a poradie podľa kurzov pri pravidle C, log loss trhu a model len z kurzov |
| 9. premenné | log prémií pred `_rank`/`_diff`; džokej/tréner za 365 dní; vyhladenie úspešností (K = 3 pri koňoch, K = 20 pri ľuďoch, priemer z 1986–1989); `last3f` zo starého merania → NaN; Listed zlúčené s bežnými dostihmi |
| 10. pravidlo C / poradie | pravidlo C = zoradenie podľa P(1.), bez ľubovoľnej váhy |
| 11. kód | premenná `riadok` odstránená; `build_model.py` s relatívnymi cestami, sám počíta penalizácie a zostaví `index.html`; stroj času používa celú históriu pred dostihom |
