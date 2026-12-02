# Predikcia umiestnenia koňa v dostihoch JRA (Umamusume edícia)

> **🎓 Verzia na učenie.** Začni súborom [`NA_UCENIE.md`](NA_UCENIE.md) (sprievodca, slovník pojmov, otázky na
> obhajobu). Notebooky a skripty majú vysvetlivky 🎓 pre začiatočníka a komentár pri každom príkaze kódu. V priečinku
> `na_citanie/` sú PDF a HTML – aj verzia „vedľa seba“ (kód vľavo, vysvetlenie riadku vpravo). Kód a výsledky sú
> rovnaké ako v odovzdanej verzii.

Študentský projekt z predmetu Machine Learning (vypracovanie vo dvojici). Zadanie je v súbore `zadanie_projekt.pdf`.

**Autori:** _doplniť mená_

**Úloha:** klasifikácia so 4 triedami – pre každého koňa v dostihu predikujeme šancu, že skončí 1., 2., 3. alebo
4. a horší, a z nej poradie koní v dostihu.
**Dáta:** Kaggle `takamotoki/jra-horse-racing-dataset` – všetky dostihy Japan Racing Association 1986 – júl 2021
(1,63 mil. štartov, ~120 tis. dostihov), scrapnuté z netkeiba.com.

## Štruktúra

| priečinok / súbor | obsah |
|---|---|
| `notebooky/00_preklad_csv.py` | preklad 4 CSV z Kaggle z japončiny do angličtiny (stĺpce aj kategórie) |
| `notebooky/01_EDA.ipynb` | exploratívna analýza: opisné štatistiky, chýbajúce hodnoty, kontrola pravdivosti dát, posun dát v čase (Listed), outliery (IQR, z-skóre), log transformácia, vzťahy k výhre (efekt boxu očistený o počet koní), korelácie, VIF |
| `notebooky/02_priprava_dat.ipynb` | čistenie, `horse_id`, cieľová premenná, feature engineering z minulých dostihov bez úniku dát (vyhladené úspešnosti, džokej a tréner za posledných 365 dní), porovnanie so súpermi v dostihu, súvis vytvorených premenných s výhrou |
| `notebooky/03_modely.ipynb` | delenie podľa času, porovnanie 6 algoritmov, GridSearchCV (PredefinedSplit), nevyvážené triedy, normalizácia v dostihu, finálny model, bootstrap, kalibrácia, porovnanie so stávkovým trhom, skupinová permutation importance, Umamusume showcase |
| `pdf/` | prekladový skript (kód + výstup behu) a všetky tri notebooky **spustené a uložené ako PDF** (s výstupmi a grafmi) |
| `apka_dream_match/` | bonus mimo zadania: interaktívna HTML apka (simulácia dostihu Umamusume koní) + skript, ktorý ju zostaví |
| `data_ukazka/` | dve menšie Excel ukážky dát s popisom stĺpcov |
| `requirements.txt` | verzie knižníc, s ktorými vznikli výstupy |
| `historia_kontrol.md` | čo sa zmenilo po kontrolách projektu |
| `NA_UCENIE.md`, `na_citanie/` | 🎓 sprievodca na učenie; notebooky a skripty s vysvetlivkami ako PDF / HTML (aj kód vedľa vysvetlenia) |

Notebooky `.ipynb` sú uložené **aj s výstupmi** (tabuľky, výpisy, grafy).

## Ako spustiť

1. Nainštalovať knižnice: `pip install -r requirements.txt` a Jupyter (`pip install notebook`) alebo VS Code.
   Ak pip presné verzie nenájde (napr. pri inej verzii Pythonu), stačí
   `pip install numpy pandas scikit-learn scipy matplotlib seaborn` – výsledky sa potom môžu líšiť
   v posledných desatinných miestach.
2. Stiahnuť dataset z Kaggle do priečinka `data/` v hlavnom priečinku projektu.
3. Preložiť dáta v priečinku `notebooky/` (Jupyter aj VS Code spúšťajú notebooky v ich priečinku, preto tam musí byť aj `data_en/`):
   ```
   cd notebooky
   python 00_preklad_csv.py ../data data_en
   ```
   Preložené dáta (~100 MB v zipe) tu nie sú kvôli veľkosti.
4. Spúšťať notebooky v poradí `01_EDA` → `02_priprava_dat` (uloží `notebooky/jra_features.pkl`) → `03_modely`.
5. Čas behu (2-jadrový stroj, 8 GB RAM): 00 ~1 min, 01 ~1 min, 02 ~4 min, 03 ~30 min.
6. Apka – z hlavného priečinka projektu (potrebuje ~4 GB voľnej pamäte, nespúšťať súčasne s notebookom 03):
   ```
   python apka_dream_match/build_model.py --features notebooky/jra_features.pkl --data notebooky/data_en
   ```
   Vytvorí `model.json`, `check.json` a `index.html`.

**Kontrolné čísla** – pri správnom behu by mali vyjsť tieto hodnoty:

| kde | má vyjsť |
|---|---|
| 00 | `race_result`: (1 626 811, 70) |
| 01 | VIF: horse_no 16,77 · bracket 15,21 · log_win_odds 8,56 · popularity 9,09 |
| 02 | `horse_no_rel` max 1,0 · uložené (1 566 522, 69) |
| 03 | 67 premenných · tréning / validácia / test 1 113 800 / 144 156 / 166 526 · HGB: learning_rate 0,05, 15 listov · 543 kôl (2 172 stromov) · log loss na teste 0,6598 · 27,64 % trafených víťazov · HGB − LR [+1,00; +2,22] p. b. |

Výstupy v `pdf/` a v `.ipynb` vznikli s verziami knižníc z `requirements.txt` (Python 3.13).

## Hlavné výsledky

Všetky rozhodnutia (algoritmus, hyperparametre, prístup k triedam, normalizácia) sa robili na validácii 2015–2017.
Finálny model je naučený na 1990–2017 a vyhodnotený na teste 2018–2021 (166 526 štartov, 12 tis. dostihov).
Test sme nepoužili na žiadne rozhodnutie – okrem tohto vyhodnotenia sú na ňom len doplnkové analýzy
(kalibrácia, porovnanie s trhom, dôležitosť premenných, showcase).

| | log loss | % trafených víťazov | top 3 prekryv (z 3) |
|---|---|---|---|
| Gradient Boosting (HGB) | 0,660 (o 12,2 % lepší ako baseline 1/n) | 27,6 % ± 0,8 | 1,45 |
| Logistická regresia | 0,669 (o 10,9 % lepší) | 26,0 % ± 0,8 | 1,42 |
| Baseline 1/počet koní | 0,751 | – | – |
| Baseline „len podiel tried“ | 0,758 | – | – |
| Favorit podľa kurzov (trh) | – | 32,3 % ± 0,8 | 1,58 |
| Náhodný tip | – | 7,6 % | 0,68 |

- **Normalizácia v dostihu:** šance na 1., 2. a 3. miesto prepočítame tak, aby v dostihu dávali súčet 100 %
  (v dostihu je presne jeden víťaz). Rozhodnuté na validácii: log loss 0,6471 → 0,6444, čo je viac ako celé ladenie
  hyperparametrov (0,0012).
- **HGB vs. LR:** na teste +1,6 p. b. trafených víťazov, 95 % interval z párového bootstrapu [+1,0; +2,2]. Už na
  validácii, pri učení na celom tréningu: +1,5 p. b. [+0,8; +2,1] – LR sa s 11× viac dátami takmer nezlepší, HGB áno.
- Log loss je na teste vyšší ako na validácii (0,660 vs. 0,644), ale nie kvôli preučeniu: v teste je v dostihoch
  menej koní (13,9 vs. 14,4), triedy 1.–3. tvoria väčší podiel a baseline sa zhoršil rovnako. Zlepšenie oproti
  baseline 1/n je v oboch obdobiach takmer rovnaké (12,2 % a 12,3 %).
- **Klasifikácia pravidlom C** (v každom dostihu presne jeden 1., 2., 3. podľa P(1.)): na teste F1 macro 0,356
  („vždy 4.+“ 0,22). Na validácii dalo pravidlo s poradím podľa modelu 0,355, s **náhodným** poradím 0,25 a s poradím
  **podľa kurzov** 0,377. `class_weight="balanced"` poradie koní nezlepšil (trafení víťazi 27,6 % → 26,7 %).
- Ladenie hyperparametrov prinieslo len ~0,2–0,35 % log loss – výsledok stojí na premenných a dátach.
- Šanca na top 3 je kalibrovaná do 2 p. b.; šanca na výhru sedí do 30 %, nad tým ju model mierne podceňuje.
- **Trh:** trh priamo z kurzov aj model len z kurzov majú log loss šance na výhru 0,2046, náš model len z histórie
  0,2179, náš model + kurzy 0,2042. Párový bootstrap ukazuje, že zlepšenie modelu s kurzami je malé, ale
  štatisticky preukázateľné (4 triedy: +0,00225 [+0,00193; +0,00258]; šanca na výhru: +0,00047 [+0,00031; +0,00062]).
  Sami trh neporazíme, ale história koňa ho vie mierne spresniť.

## Známe limity

- Nastavenia Decision Tree, RF a KNN v porovnaní algoritmov sú ručné; porovnanie beží na vzorke 100 tis. riadkov.
- GridSearch beží na vzorke 300 tis. trénovacích riadkov (+ celá validácia) a na jednom časovom reze; early stopping
  v HGB používa náhodných 10 % trénovacích riadkov (nie posledné roky).
- HGB dostáva imputované a one-hot dáta (kvôli jednotnému porovnaniu všetkých modelov), hoci vie s NaN pracovať sám.
- Úlohu riešime ako klasifikáciu každého koňa zvlášť + normalizáciu v dostihu. Alternatívou sú modely, ktoré priamo
  radia kone v dostihu (podmienený logit, ranking modely), alebo jednoduchšia binárna úloha „top 3 áno/nie“.
  Pravidlo C zoraďuje kone podľa P(1.) aj pri 2. a 3. mieste; iné poradie sme neskúšali.
- Nepoužíva sa trieda dostihu a jej zmena (povýšenie/zostup) – názvy tried sa v čase menili a bolo by ich treba
  zjednotiť (podobne ako pri Listed); chýba aj rodokmeň.
- Priemer na vyhladenie úspešností je z rokov 1986–1989 (výhra 8,9 %; v rokoch 1990–2014 7,4 %, lebo neskôr boli
  v dostihoch väčšie polia koní). Vyhladená úspešnosť koní s málo štartami je preto mierne nadhodnotená – odchýlka
  K · (priemer − skutočná úspešnosť) / (štarty + K) s počtom štartov klesá k nule. Hlavnému modelu by stačil aj priemer
  z tréningových rokov 1990–2014; staršie roky potrebuje stroj času, ktorý hodnotí dostihy z rokov 1991–1993.
  Konštanty K = 3 a K = 20 sú zvolené ručne (neladili sa).
- Kurzy v dátach sú konečné (po uzavretí stávok), takže ROI ani model s kurzami nie sú stratégia, ktorá by sa dala
  presne takto hrať – ide o porovnanie informácie.
- Stroj času (Nice Nature 1991–1993) sa na rozdiel od hlavného modelu učí aj na rokoch 1986–1989, v ktorých kone ešte
  nemajú históriu – bez nich by mal model pre rok 1991 menej ako 2 roky dát.
- V `00_preklad_csv.py` sa pri niektorých menších dostihoch preloží len časť názvu (napr. „ラジオたんぱ杯3yo S“);
  model názvy dostihov nepoužíva.
- **Apka Dream Match** používa iný, jednoduchší model (logistická regresia s vhodnosťou na vzdialenosť, počítaná
  v JavaScripte; zhoda s Pythonom overená na 10⁻¹⁶). Vplyv vzdialenosti a povrchu sa model z dát takmer nenaučil
  (kone v JRA bežia prevažne na tratiach, ktoré im sedia), čo apka uvádza. Staty koní a hranice písmen v apke sú
  vlastné metriky inšpirované hrou.

## Použitie AI

Pri programovaní a kontrole kódu sme si pomáhali AI asistentom (Claude). Opravy po kontrolách sú opísané
v `historia_kontrol.md`.
