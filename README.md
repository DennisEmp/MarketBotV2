<div align="center">

# 📈 MarketBot V2

**Sistema multi-agente per l'analisi dei mercati azionari USA, completamente automatico, che lavora e comunica su Telegram.**

Quattro "analisti virtuali" con metodologie diverse scansionano ogni mattina centinaia di titoli, un digest unico riassume i setup migliori, il bot risponde on-demand con chart e analisi AI, e di notte il sistema verifica i risultati reali e si ricalibra da solo.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Telegram](https://img.shields.io/badge/python--telegram--bot-20%2B-26A5E4?logo=telegram&logoColor=white)
![APScheduler](https://img.shields.io/badge/APScheduler-3.x-4B8BBE)
![yfinance](https://img.shields.io/badge/dati-yfinance-6001D2)
![SQLite](https://img.shields.io/badge/learning-SQLite-003B57?logo=sqlite&logoColor=white)
![LightGBM](https://img.shields.io/badge/ML-LightGBM-9ACD32)
![OpenRouter](https://img.shields.io/badge/LLM-OpenRouter-111111)

</div>

> [!WARNING]
> MarketBot è uno strumento di **analisi**, non di consulenza finanziaria. **Non esegue ordini**: segnala setup, livelli e probabilità. Ogni decisione operativa resta tua. L'analisi tecnica è probabilistica e i risultati passati non garantiscono quelli futuri.

---

## 📑 Indice

1. [Cosa fa](#-cosa-fa)
2. [Architettura](#-architettura)
3. [La giornata tipo (scheduler)](#-la-giornata-tipo-scheduler)
4. [Universo dei titoli](#-universo-dei-titoli)
5. [Gli agenti](#-gli-agenti)
   - [Agente 1 — News Macro](#%EF%B8%8F-agente-1--news-macro)
   - [Elite Agent](#-elite-agent)
   - [Predictive Agent (Agente 2)](#-predictive-agent-agente-2)
   - [Murphy Agent](#-murphy-agent)
   - [Screener](#-screener)
   - [Supervisor Agent](#%EF%B8%8F-supervisor-agent)
6. [Daily Digest e ranking combinato](#-daily-digest-e-ranking-combinato)
7. [Messaggi di mercato e alert real-time](#-messaggi-di-mercato-e-alert-real-time)
8. [Il bot Telegram interattivo](#-il-bot-telegram-interattivo)
9. [Sistema di auto-apprendimento](#-sistema-di-auto-apprendimento)
10. [Installazione](#%EF%B8%8F-installazione)
11. [Configurazione (.env)](#-configurazione-env)
12. [Avvio e comandi](#%EF%B8%8F-avvio-e-comandi)
13. [Struttura del progetto](#-struttura-del-progetto)
14. [File generati in `data/`](#-file-generati-in-data)
15. [Database `learning.db`](#%EF%B8%8F-database-learningdb)
16. [Sicurezza](#-sicurezza)
17. [Stato dei moduli e limiti noti](#-stato-dei-moduli-e-limiti-noti)

---

## ✨ Cosa fa

| | Funzione | Dettaglio |
|---|---|---|
| 🌅 | **Report di mercato** | Heatmap globale (32 ETF: indici, settori, paesi, commodity, bond, crypto) + VIX, DXY, rendimenti, Fear & Greed CNN, Put/Call ratio, Copper/Gold ratio. Tre volte al giorno. |
| 🏆 | **4 agenti di scoring** | Elite (Weinstein/Minervini/Wyckoff/O'Neil…), Predictive (momentum 1-3 giorni con pesi adattivi), Murphy (analisi tecnica classica), Screener (momentum attuale). |
| 🎯 | **Daily Digest** | Un unico messaggio alle 10:15 con il ranking combinato, la sezione *Confluenza* (titoli segnalati da 2+ agenti) e un bottone per ogni ticker. |
| 🔻 | **Short Top 20** | Candidati ribassisti da Predictive + Screener short. |
| ⚡ | **Alert real-time** | Ogni 5 minuti durante la sessione USA, con soglie dinamiche basate sull'ATR. |
| 📊 | **Chart on-demand** | Scrivi un ticker → scegli timeframe (1m → 1W) e profilo di analisi → ricevi un chart a 4 pannelli con i pattern evidenziati. |
| 🧠 | **Analisi AI** | "Sintetizzatore" e "Avvocato del Diavolo" via LLM (OpenRouter). |
| 🔁 | **Auto-apprendimento** | Verifica notturna degli esiti reali, pesi bayesiani per regime, LightGBM, Q-learning, drift detection, ottimizzazione CMA-ES settimanale. |
| 🛡️ | **Supervisione** | Health check degli agenti con riavvio automatico, track record ufficiale e report settimanale delle performance. |

**Cosa NON fa:** non apre posizioni, non si collega a broker, non garantisce profitti.

---

## 🏗 Architettura

```mermaid
flowchart LR
    subgraph EXT["🌐 Fonti esterne"]
        YF["yfinance<br/>OHLCV · macro · earnings"]
        LISTS["S&P 500 GitHub dataset<br/>S&P 400/600 Wikipedia<br/>NASDAQ Trader"]
        WEB["CNN Fear-Greed<br/>Investing.com RSS"]
        NEWS["20 feed RSS<br/>Reddit · StockTwits · X"]
        LLM["OpenRouter<br/>Claude Haiku 4.5"]
    end

    subgraph CORE["⚙️ main.py"]
        SCH["APScheduler<br/>src/scheduler.py<br/>Europe/Rome"]
        BOT["Bot Telegram polling<br/>src/bot_handler.py<br/>thread separato"]
    end

    subgraph UNIV["🌍 Universo"]
        UM["universe_manager<br/>liquid_cache.json<br/>~1.900 ticker liquidi"]
        BL["blacklist.json"]
    end

    subgraph AGENTS["🤖 Agenti"]
        A1["🗞️ News Agent<br/>manuale"]
        EL["🏆 Elite"]
        PR["🔮 Predictive"]
        MU["📐 Murphy"]
        SC["📈 Screener"]
    end

    subgraph OUT["📁 data/*.json"]
        J["elite_premarket · predictive_top100<br/>murphy_top20 · screener_top10<br/>predictive_short20 · screener_short20"]
    end

    subgraph LEARN["🧠 Learning"]
        ORCH["learning_orchestrator.py"]
        DB[("learning.db<br/>SQLite · 20 tabelle")]
        PH["pattern_history/"]
    end

    DIG["🎯 Daily Digest<br/>ranking combinato + ML"]
    SUP["🛡️ Supervisor"]
    TG(["📱 Telegram"])

    LISTS --> UM
    YF --> UM
    BL -.-> UM
    NEWS --> A1
    A1 -->|agent1_output.json| PR
    A1 -->|macro bias| MU
    UM --> EL & PR & MU & SC
    YF --> EL & PR & MU & SC
    EL & PR & MU & SC --> J
    J --> DIG
    DIG --> TG
    DIG -->|pick del giorno| SUP
    SUP -->|track record| DB
    SUP -.->|riavvio se stale| AGENTS
    SCH --> AGENTS & DIG & SUP & ORCH
    PR & MU <-->|enrich + ingest| ORCH
    ORCH <--> DB
    ORCH --> PH
    WEB --> SCH
    BOT <--> TG
    BOT --> J
    BOT --> LLM
```

**Principi di design**

- **Gli agenti non si parlano direttamente**: ognuno scrive un JSON in `data/`, il Digest e il bot li leggono. Un agente che fallisce non blocca gli altri.
- **Calcolo separato dalla comunicazione**: dalle 09:05 alle 09:45 gli agenti calcolano in silenzio, alle 10:15 parte un solo messaggio.
- **Fail-safe ovunque**: i moduli di learning e ML sono importati in modo "lazy" con fallback. Se LightGBM, scikit-learn o `cma` mancano, il sistema gira con i pesi di default.
- **Un solo processo**: `main.py` avvia il bot in un thread e lo scheduler nell'event loop asyncio.

---

## 📅 La giornata tipo (scheduler)

Tutti gli orari sono **Europe/Rome** e sono definiti in [`src/scheduler.py`](src/scheduler.py).

### Giorni feriali (lun–ven)

| Ora | Job | Cosa fa | Telegram |
|---|---|---|:---:|
| 08:00 *(lun)* | `job_supervisor_weekly_report` | Report settimanale del track record: win rate, alpha e Sharpe per agente e regime | ✅ |
| 08:30 *(lun)* | `job_weekly_macro` | Calendario economico della settimana (Investing.com) + report del sistema di learning | ✅ |
| **09:00** | `job_premarket` | Heatmap globale + macro + Fear & Greed + Put/Call + Copper/Gold + alert | ✅ 🖼️ |
| 09:05 | `job_elite_premarket` | Elite score su 500 ticker → `elite_premarket.json` | — |
| 09:15 | `job_top_picks` | Screener long (top 20) e short (top 20) → `screener_top10.json`, `screener_short20.json` | — |
| 09:30 | `job_predictive_agent` | Backtest, aggiornamento pesi, analisi 500 ticker → `predictive_top100.json`, `top10_bullish.json`, `predictive_short20.json` | — |
| 09:45 | `job_murphy_agent` | Murphy score su 500 ticker → `murphy_top20.json` | — |
| 10:05 | `job_supervisor_health_check` | Verifica che ogni JSON abbia meno di 90 minuti, altrimenti rilancia l'agente | ⚠️ solo se problemi |
| **10:15** | `job_daily_digest` | **Daily Digest** con bottoni + **Short Top 20**. Logga i pick nel track record e avvia lo scan silenzioso dei pattern | ✅ |
| 14:00–22:55 *(ogni 5 min)* | `job_realtime_alerts` | Breakout/crolli su 5 minuti con soglia ATR, livelli VIX | ✅ se scatta |
| **15:30** | `job_wallstreet` | Heatmap all'apertura di Wall Street + earnings del giorno | ✅ 🖼️ |
| 15:45 | `job_elite_postopen` | Elite post-apertura: ORB + VWAP intraday + Float Factor sui top 50 | ✅ |
| **22:00** | `job_recap` | Recap di fine giornata con heatmap | ✅ 🖼️ |

### Tutte le notti

| Ora | Job | Cosa fa | Telegram |
|---|---|---|:---:|
| 02:00 | `job_blacklist_check` | Riprova i ticker in blacklist e recupera quelli tornati validi | ✅ se recuperati |
| 02:15 | `job_supervisor_verify_outcomes` | Scarica i prezzi reali e compila gli esiti a 1 e 3 giorni dei pick del Digest | — |
| 02:30 | `job_learning_cycle` | Ciclo di apprendimento completo (15 step, vedi [sotto](#ciclo-notturno-0230)) | ✅ |

### Domenica

| Ora | Job | Cosa fa | Telegram |
|---|---|---|:---:|
| 01:00 | `job_universe_refresh` | Ricostruisce la cache dei ticker liquidi (5-10 min) | ✅ |
| 03:00 | `job_weekly_optimization` | Ottimizzazione CMA-ES dei pesi Elite (obiettivo: Sharpe) | ✅ |

### Sequenza della mattina

```mermaid
sequenceDiagram
    autonumber
    participant S as ⏰ Scheduler
    participant E as 🏆 Elite
    participant SC as 📈 Screener
    participant P as 🔮 Predictive
    participant M as 📐 Murphy
    participant D as 📁 data/
    participant SV as 🛡️ Supervisor
    participant DG as 🎯 Digest
    participant L as 🧠 learning.db
    participant T as 📱 Telegram

    S->>T: 09:00 Heatmap pre-market
    S->>E: 09:05 run_premarket()
    E->>D: elite_premarket.json (top 20 + top 50)
    S->>SC: 09:15 run_screener() + run_screener_short()
    SC->>D: screener_top10.json, screener_short20.json
    S->>P: 09:30 run()
    P->>L: pesi bayesiani per regime
    P->>D: predictive_top100.json, predictive_short20.json
    P->>L: ingest predizioni
    S->>M: 09:45 run()
    M->>D: murphy_top20.json
    M->>L: ingest predizioni
    S->>SV: 10:05 health check
    SV-->>D: file freschi (meno di 90 min)?
    alt file scaduto o mancante
        SV->>S: rilancia il job dell'agente
        SV->>T: report health (solo se problemi)
    end
    S->>DG: 10:15 send_daily_digest()
    DG->>D: legge i 4 JSON
    DG->>T: Digest + bottoni inline
    DG->>T: Unified Short Top 20
    DG->>L: log pick nel track record
    DG->>D: pattern_history/AAAA-MM-GG.json
```

---

## 🌍 Universo dei titoli

L'universo è **solo azionario USA** e viene costruito una volta a settimana per non consumare la quota di yfinance ogni mattina.

```mermaid
flowchart LR
    A["S&P 500<br/>GitHub dataset"] --> U
    B["S&P 400 MidCap<br/>Wikipedia"] --> U
    C["S&P 600 SmallCap<br/>Wikipedia"] --> U
    D["~300 growth/momentum<br/>lista curata"] --> U
    U["fetch_us_universe()<br/>dedup + blacklist"] --> F{"Volume medio ≥ 500k<br/>ATR% ≥ 0,3"}
    F -->|sì| CACHE[("liquid_cache.json<br/>valida 7 giorni<br/>ordinata per volume")]
    F -->|no| X["scartato"]
    CACHE --> TOP["Elite · Predictive · Murphy<br/>primi 500 per volume"]
    CACHE --> ALL["Screener<br/>tutta la cache"]
```

- **Refresh**: domenica alle 01:00 (`job_universe_refresh`). Se la cache manca o ha più di 7 giorni, `get_tradeable_universe()` la ricostruisce al volo.
- **Dimensione**: circa 1.900 ticker liquidi (1.924 all'ultimo refresh salvato).
- **Blacklist** (`src/blacklist.py`): i ticker con download falliti o dati insufficienti finiscono in `data/blacklist.json` e vengono ricontrollati ogni notte alle 02:00.
- **Fallback**: se la cache non è disponibile, lo screener usa le liste NASDAQ Trader con `prefilter_by_volume()`.

---

## 🤖 Gli agenti

### 🗞️ Agente 1 — News Macro

**File:** `news_agent.py` · **Output:** `data/agent1_output.json`, `data/agent1_knowledge.json`

Costruisce il contesto macro che poi usano Predictive e Murphy.

1. **Raccolta**: 20 feed RSS (Bloomberg, CNBC, MarketWatch, Investing, FT, Il Sole 24 Ore, BCE, Fed, Yahoo Finance, OilPrice, Reuters, ANSA, WSJ, AP, Seeking Alpha, Benzinga, ZeroHedge, TheStreet, Barron's, Nasdaq), più Reddit (opzionale), StockTwits (API pubblica) e X/Twitter (opzionale).
2. **Deduplica** per n-grammi del titolo.
3. **Scoring 0-100 per articolo**: +10 per ogni keyword macro, +15 se la fonte è Fed o BCE, +10 se contiene percentuali, −5 per articoli d'opinione. Il punteggio viene moltiplicato per l'affidabilità storica della fonte, imparata dal modulo `news_tracker`.
4. **Sentiment** bullish/bearish/neutral per articolo.
5. **Sintesi macro**:
   - `macro_bias`: `risk-on` / `risk-off`
   - `risk_level`: 1-10
   - `sector_boosts`: settori favoriti tra defense, energy, tech, gold, pharma, finance
   - postura di Fed (hawkish/dovish) e BCE (hawkish/neutral)
   - top news, ticker citati, sentiment social, ticker trending
6. **Memoria**: la knowledge base salva keyword, fonti affidabili e lo storico degli ultimi 30 run.

> [!NOTE]
> L'Agente 1 **non è nello scheduler**: va lanciato a mano (`python news_agent.py`) oppure aggiunto come job. Se `agent1_output.json` manca, Predictive usa un contesto macro neutro (`neutral`, rischio 5).

---

### 🏆 Elite Agent

**File:** `elite_agent.py` + `src/elite_scorer.py` · **Output:** `data/elite_premarket.json`, `data/elite_postopen.json`

Applica le strategie dei grandi trader della storia a 500 ticker, usando circa un anno di dati giornalieri (260 sedute) e confrontando ogni titolo con SPY.

#### Pre-market (09:05)

| Componente | Autore / metodo | Peso default |
|---|---|:---:|
| **Stage Analysis** (MA150 crescente) | Stan Weinstein | 20% |
| **Relative Strength** vs SPY (3m 40%, 6m 30%, 12m 30%) | William O'Neil (IBD) | 15% |
| **VCP** (Volatility Contraction Pattern) | Mark Minervini | 15% |
| **Wyckoff** (Sign of Strength, Spring) | Richard Wyckoff | 15% |
| **Pivot e breakout a 5 giorni** | Jesse Livermore | 10% |
| **OOPS** (apertura sotto il minimo di ieri e recupero) | Larry Williams | 8% |
| **Holy Grail** (ADX > 25 e rimbalzo sulla EMA14) | Linda Raschke | 8% |
| **Triple Screen** | Alexander Elder | 5% |
| **Pocket Pivot** | Minervini / Morales | 4% |

I pesi vengono sostituiti da quelli ottimizzati via CMA-ES (`data/optimized_weights.json`) quando disponibili.

**Filtri e aggiustamenti:**

- ❌ **Filtro hard Stage 3/4**: i titoli in distribuzione o declino vengono esclusi.
- ❌ **Buying exhaustion**: scartato se la microstruttura indica distribuzione istituzionale.
- ➕ Gap di apertura: +5 se ≥ 2%, +2 se ≥ 0,5%.
- 🔬 **Microstruttura** (`src/microstructure_features.py`: Chaikin Money Flow, True Strength Index, Kaufman Efficiency Ratio, illiquidità di Amihud): blend 85% regole + 15% micro-score, CMF ±4, cross dello zero del TSI +3, divergenza prezzo/volume −5.
- 🕐 **Multi-Timeframe** (`src/mtf_analysis.py`, settimanale → giornaliero → 4h) sui top 50: `elite_score = 85% elite + 15% mtf_score`.

#### Post-open (15:45)

Ricarica i top 50 del pre-market, scarica i dati intraday a 15 e 5 minuti e ricalcola:

```text
postopen_score = (50% elite_premarket + 25% ORB + 25% VWAP intraday) × float_factor
```

| Float (azioni in circolazione) | Moltiplicatore |
|---|:---:|
| < 5M | ×2,0 |
| < 20M | ×1,5 |
| < 50M | ×1,2 |
| < 200M | ×1,0 |
| ≥ 200M (large cap) | ×0,95 |

Invia su Telegram un riepilogo e le schede dei top 5, con stop (entry − 1,5 ATR) e target (entry + 2 ATR).

---

### 🔮 Predictive Agent (Agente 2)

**File:** `predictive_agent.py` · **Output:** `data/predictive_top100.json`, `data/top10_bullish.json`, `data/predictive_short20.json`, `data/predictive_learning.json`

Agente orientato al day-trading con orizzonte di 1-3 giorni e pesi che si adattano da soli.

**Pipeline:**

```mermaid
flowchart TD
    A["1 · Backtest predizioni passate<br/>1-7 giorni fa"] --> B["Aggiorna pesi componenti<br/>predictive_learning.json"]
    B --> C{"Pesi bayesiani<br/>per il regime attuale?"}
    C -->|sì| W["usa pesi da learning.db"]
    C -->|no| W2["usa pesi JSON"]
    W & W2 --> D["2 · Contesto macro<br/>agent1_output.json"]
    D --> E["3 · Universo: primi 500 per volume"]
    E --> F["4 · Download batch da 50<br/>65 giorni giornalieri"]
    F --> G["Analisi parallela per ticker"]
    G --> H["Filtro earnings<br/>entro 2 giorni"]
    H --> I["Top 20 long · ordinati per score_1d"]
    G --> J["Short: bear_score ≥ 52<br/>Top 20 short"]
    I --> K["enrich_prediction()<br/>regime · confidence · win prob · azione RL"]
    K --> L[("ingest in learning.db")]
```

**Le 4 componenti** (ciascuna 0-100, dove 50 è neutro):

| Componente | Fonte | Peso multi-day | Peso 1-day |
|---|---|:---:|:---:|
| `ta` | `compute_deep_analysis()`: RSI9, MACD veloce, ATR, ADX, Volume/OBV, VWAP, StochRSI, Williams %R, trend OBV, EMA ribbon | 0,40 | 0,22 |
| `pattern` | `detect_all_patterns()` | 0,28 | 0,18 |
| `momentum` | momentum di prezzo recente | 0,20 | **0,42** |
| `volume` | volume spike vs media | 0,12 | 0,18 |

```text
pred_score = clip( Σ wᵢ · componenteᵢ + macro_adj , 0, 100 )     → potenziale a 3 giorni
score_1d   = stessa formula con WEIGHTS_1D (+5 se gap-up > 1% e volume ≥ 68)
```

**`macro_adj`** (da −20 a +15, più il boost news del learning):

| Condizione | Effetto |
|---|:---:|
| `risk-on` / `neutral` / `risk-off` | +10 / +2 / −15 |
| `risk_level` ≥ 8 / ≥ 6 | −10 / −5 |
| Settore del ticker tra i `sector_boosts` | +8 |

**Soglie:** TA score minimo 35 · `pred_score` minimo 52 (57 se `risk_level` ≥ 8) · esclusi i ticker con earnings entro 2 giorni (controllo sui primi 120).

**Auto-learning interno:** per ogni componente confronta il punteggio medio nelle predizioni vinte e in quelle perse, poi `w_nuovo = clip(w + 0,03 · Δ, 0,05, 0,65)` e normalizza a somma 1. Servono almeno 3 predizioni verificate.

> [!NOTE]
> Il file si chiama ancora `predictive_top100.json` per compatibilità, ma contiene la **top 20**.

---

### 📐 Murphy Agent

**File:** `murphy_agent.py` + `src/murphy_ranking.py` · **Output:** `data/murphy_top20.json`

Implementa la checklist "top-down" del capitolo 19 di *Technical Analysis of the Financial Markets* di John J. Murphy su 500 ticker (260 sedute).

| Blocco (capitolo) | Segnali | Punti |
|---|---|:---:|
| **Trend** (cap. 3-4, 8, 9) | Prezzo > SMA200 crescente (+20), > SMA50 crescente (+10), massimi e minimi crescenti, Dow Theory (+10) | max **+40** |
| **Pattern** (cap. 5-6) | Continuazione: triangolo ascendente, bull flag, breakout di rettangolo (+15) · Inversione: testa e spalle rovesciato, doppio minimo (+15) · Testa e spalle o doppio massimo completato (−20) | max **+30** |
| **Volume** (cap. 7) | Breakout con volume ≥ 1,5× la media | max **+10** |
| **Oscillatori** (cap. 10) | RSI sano 40-60 (+10), MACD rialzista (+8) · Divergenza ribassista (−15), RSI > 75 parabolico (−10) | max **+18** |
| **Candele** (cap. 12) | Hammer, engulfing, morning star su supporto | max **+5** |

- **Soglia minima**: 40 punti · **Confidence**: alta ≥ 72, media ≥ 50, altrimenti bassa.
- **Setup operativo**: entry tra −1% e +0,5% dal prezzo · stop a prezzo − 1,5 ATR · target sulla resistenza più vicina (swing high), altrimenti prezzo + 3 ATR.
- Ogni pick viene arricchito dal Learning Orchestrator (regime, confidence calibrata, win probability, azione RL) e salvato nel DB.

---

### 📈 Screener

**File:** `src/screener.py` · **Output:** `data/screener_top10.json` (top 20), `data/screener_short20.json`

Misura il **momentum attuale** su tutta la cache (~1.900 ticker), scaricando 60 giorni in batch da 100 con 3 tentativi.

| Criterio | Punti (bull) |
|---|---|
| RSI 14 nella zona sana (soglie calibrate per settore) | fino a +20 |
| MACD: crossover rialzista o sopra la signal | fino a +20 |
| Volume spike rispetto alla media | fino a +20 |
| Prezzo > SMA20 > SMA50 | fino a +20 |
| Variazione percentuale di oggi | fino a +10 |
| Posizione nelle Bande di Bollinger | fino a +10 |

Tiene i titoli con score > 20 e restituisce la top 20. Lo screener short (`compute_bear_score`) applica la logica speculare. Ogni pick include il link a TradingView con l'exchange corretto.

---

### 🛡️ Supervisor Agent

**File:** `supervisor_agent.py` + `src/track_record.py`

| Funzione | Quando | Dettaglio |
|---|---|---|
| **Health check** | 10:05 lun-ven | Controlla che `elite_premarket`, `predictive_top100`, `murphy_top20` e `screener_top10` abbiano meno di 90 minuti. Scrive l'esito nella tabella `agent_health`. |
| **Auto-recovery** | subito dopo | Rilancia il job dell'agente scaduto. Dopo 2 fallimenti consecutivi invia un alert su Telegram. |
| **Track record** | 10:15 | Salva i pick del Digest in `daily_picks_log` (idempotente). |
| **Verifica esiti** | 02:15 | Esito a 1 e 3 giorni di borsa e alpha rispetto a SPY. Un pick è *win* se guadagna almeno l'1,5%. |
| **Report settimanale** | lunedì 08:00 | Win rate, alpha e Sharpe per agente e per regime. |

---

## 🎯 Daily Digest e ranking combinato

**File:** `src/daily_digest.py`

Alle 10:15 legge i JSON dei quattro agenti e unisce i pick per ticker.

```mermaid
flowchart LR
    E["🏆 Elite<br/>elite_score"] -->|× 0,38| SUM
    P["🔮 Predictive<br/>score_1d"] -->|× 0,28| SUM
    M["📐 Murphy<br/>murphy_score"] -->|× 0,24| SUM
    S["📈 Screener<br/>score"] -->|× 0,10| SUM
    SUM["Σ score pesati"] --> CONF["+5 per ogni fonte<br/>oltre la prima"]
    CONF --> ML{"LightGBM<br/>disponibile?"}
    ML -->|sì, top 40 con dati Elite| BLEND["0,65 × combined<br/>+ 0,35 × P(win) × 100"]
    ML -->|no| RANK
    BLEND --> RANK["Ranking finale"]
    RANK --> MSG["📱 Messaggio + bottoni"]
```

```text
combined_score = min(100, Σ scoreᵢ · wᵢ + 5 · (n_fonti − 1))
```

**Struttura del messaggio:**

```text
╔══════════════════════════════╗
║  🎯 DAILY DIGEST  09/12 10:15
║  🐂 BULL  ·  🟢 Risk-ON
╚══════════════════════════════╝

⭐ CONFLUENZA — 2+ agenti concordano
  🔥 TICKER  🏆🔮📐  Score: 78.4
       🏆81  🔮74  📐69  Gap:+1.2%

🏆 ELITE — Weinstein · Minervini · Wyckoff · O'Neil
  🥇 TICKER  84  S2  RS:+35  Vol:1.8x
  …
🔮 PREDITTIVO — AI momentum 1-day
📐 MURPHY — Analisi tecnica classica
📈 SCREENER — Momentum attuale

[ bottoni inline: un ticker per bottone, max 30 ]
```

*(I ticker e i valori sopra sono solo un esempio di formato.)*

Cliccando un ticker si apre una **scheda di dettaglio** con i punteggi di ogni agente, lo Stage, i flag (VCP, OOPS, Holy Grail, Spring, Pocket Pivot…), RSI, volume, trend, pattern, confidence, probabilità di vittoria del meta-modello, azione suggerita dall'agente RL, stop e target. Sotto ci sono i bottoni per il chart e l'analisi AI.

Subito dopo parte la **Unified Short Top 20** (`src/unified_top25.py`): i candidati short di Predictive (`bear_score × 0,88`) uniti a quelli dello screener. Se un ticker compare in entrambi: `(bear + screener) / 2 + 5`.

---

## 🌅 Messaggi di mercato e alert real-time

### Heatmap (09:00 · 15:30 · 22:00)

`src/fetcher.py` + `src/heatmap.py` + `src/messages.py`

- **Heatmap treemap** di 32 ETF (S&P 500, Nasdaq, Dow, Russell, Europa, Germania, Italia, Giappone, Cina, India, Brasile, emergenti, 11 settori SPDR, oro, argento, petrolio, gas, obbligazioni TLT/SHY/HYG, Bitcoin, Ethereum). La dimensione dei riquadri è il controvalore scambiato, il colore la variazione percentuale.
- **Macro**: VIX, DXY, rendimenti 10Y e 2Y, oro, petrolio, BTC.
- **Sentiment**: Fear & Greed CNN, Put/Call ratio, Copper/Gold ratio (espansione o contrazione).
- **Alert automatici**: VIX ≥ 25 o ≥ 30, ETF con movimenti di ±3% nella giornata.
- **15:30**: in più gli earnings del giorno.

### Alert real-time (ogni 5 minuti)

`src/realtime_alerts.py`

| Elemento | Regola |
|---|---|
| **Watchlist** | SPY, QQQ, IWM, BTC-USD, ETH-USD, GLD, USO, ^VIX, ^TNX, DXY |
| **Soglia dinamica** | `1,5 × ATR(14 candele da 5m)` in % del prezzo, limitata tra 0,8% e 8% |
| **Segnale** | 🟢 BREAKOUT se la variazione sull'ultima candela da 5m supera la soglia, 🔴 CROLLO se scende sotto −soglia |
| **VIX** | livelli assoluti: ⚠️ ≥ 25, 🚨 ≥ 35 |
| **Anti-spam** | cooldown di 20, 30 o 45 minuti in base alla volatilità dell'asset, cache dei dati di 90 secondi |

---

## 📱 Il bot Telegram interattivo

**File:** `src/bot_handler.py`, `src/chart_pattern.py`, `src/pattern_detector.py`, `src/ai_analyst.py`

### Comandi

| Comando | Funzione |
|---|---|
| `/start` | Messaggio di benvenuto con esempi di ticker |
| `/help` | Elenco dei comandi e dei profili di analisi |
| `/accuracy` | Win rate storico dei 4 profili pattern a 1, 3 e 5 giorni (aggiorna gli esiti prima di rispondere) |
| `/optimizer` | Pattern più e meno affidabili secondo l'ottimizzatore |
| *qualsiasi ticker* | Es. `AAPL`, `NVDA`, `ENI.MI`, `ASML.AS`, `BTC-USD`: scheda (se il ticker è stato analizzato dagli agenti) + scelta del timeframe |

### Flusso di interazione

```mermaid
flowchart TD
    U(["👤 Utente"]) -->|scrive AAPL| H["handle_ticker()"]
    U -->|click nel Digest| DG["callback digest|TICKER"]
    H & DG --> ENR["Dati del Digest<br/>+ arricchimento dai 4 JSON agenti"]
    ENR --> CARD["📋 Scheda ticker<br/>se presente nei report"]
    CARD --> KB["⌨️ Tastiera"]
    KB --> TF["1m · 5m · 15m · 1h · 4h · 1D · 1W"]
    KB --> AI1["🧠 Analisi AI"]
    KB --> AI2["😈 Rischi"]
    KB --> INFO["📘 Info indicatori"]
    TF --> AG["Scelta profilo:<br/>🔍 Generale · 📐 Murphy · 🏆 Elite · 🔮 AI"]
    AG --> CH["generate_pattern_chart()"]
    CH --> IMG["🖼️ Chart PNG a 4 pannelli<br/>+ caption con i pattern"]
    AI1 --> LLM["OpenRouter<br/>Sintetizzatore"]
    AI2 --> LLM2["OpenRouter<br/>Avvocato del Diavolo"]
    LLM & LLM2 -.->|ticker non nei report| LIVE["fallback dati live yfinance<br/>prezzo · RSI · trend · volume"]
```

### Chart a 4 pannelli

- **Prezzo**: candele, Bande di Bollinger (20, 2σ), sfondo colorato in base al trend (EMA 60 vs EMA 200), pattern evidenziati con box e frecce.
- **RSI**, **MACD**, **Volume** nei pannelli sotto.
- Massimo 80 candele per leggibilità. Il 4h è ricostruito aggregando le candele orarie (yfinance non ha il 4h nativo).

| Timeframe | Intervallo yfinance | Storico scaricato |
|---|---|---|
| 1m / 5m / 15m | 1m / 5m / 15m | 7 / 30 / 60 giorni |
| 1h / 4h | 1h (4h ricampionato) | 120 / 200 giorni |
| 1D / 1W | 1d / 1wk | 365 / 1000 giorni |

### I 4 profili di analisi pattern

Ogni profilo usa detector diversi e pesi propri, quindi lo stesso grafico produce letture davvero diverse.

| Profilo | Detector esclusivi | Boost per categoria | Particolarità |
|---|---|---|---|
| 🔍 **Generale** | — (tutti i principali) | nessuno | visione bilanciata |
| 📐 **Murphy** | Trendline e canali | strutturali ×1,40 · S/R ×1,25 · candele ×0,85 | rialzista e ribassista |
| 🏆 **Elite** | VCP, breakout dei massimi a 52 settimane | strutturali ×1,35 · S/R ×0,90 | pattern bearish penalizzati (×0,65), focus sullo Stage 2 |
| 🔮 **AI** | Divergenze RSI (+ volume spike, three pushes, fake breakout) | predittivi ×1,50 · strutturali ×1,15 · S/R ×0,75 | segnali più vecchi di 28 barre dimezzati |

Detector disponibili (`src/pattern_detector.py`): supporti e resistenze, livelli del giorno precedente, livelli EMA, doppio massimo e doppio minimo, testa e spalle, triangoli, flag, pattern di candele, three pushes, fake breakout, trendline e canali, VCP, breakout a 52 settimane, divergenze RSI, volume surge.

### Analisi AI (OpenRouter)

| Bottone | Funzione | Ruolo |
|---|---|---|
| 🧠 **Analisi AI** | `synthesize_ticker()` | Incrocia i dati di tutti gli agenti e il regime di mercato e scrive un'analisi critica sintetica in italiano |
| 😈 **Rischi** | `devil_advocate()` | Cerca i punti deboli del setup e i motivi per **non** entrare |

Modello: `anthropic/claude-haiku-4-5` via OpenRouter. Serve `OPENROUTER_API_KEY`: senza chiave il bot risponde con un avviso e tutto il resto funziona.

---

## 🧠 Sistema di auto-apprendimento

Il learning lavora su più livelli, tutti con fallback: se un modulo fallisce, gli agenti continuano con i pesi di default.

```mermaid
flowchart LR
    subgraph DAY["☀️ Di giorno"]
        P["Predictive / Murphy"] -->|ingest_predictions| DB[("learning.db")]
        DG["Daily Digest"] -->|log_daily_picks| DB
        DG -->|scan 4 profili sui top 50| PH[("pattern_history/")]
    end
    subgraph NIGHT["🌙 Di notte"]
        V["Verifica esiti reali<br/>vs SPY"] --> UPD["Aggiorna modelli"]
    end
    subgraph USE["🔁 Il giorno dopo"]
        W["Pesi bayesiani per regime"]
        C["Confidence calibrata"]
        WP["Win probability"]
        RL["Azione RL"]
        PB["Boost dei pattern"]
        EW["Pesi Elite CMA-ES"]
    end
    DB --> V
    PH --> V
    UPD --> W & C & WP & RL & PB & EW
    W & C & WP & RL --> P
    PB --> DG
    EW --> E["Elite scorer"]
```

### Ciclo notturno (02:30)

`LearningOrchestrator.run_nightly_learning()`:

| # | Step | Modulo |
|:--:|---|---|
| 1 | Rileva e registra il **regime di mercato** | `regime_detector` |
| 2 | **Verifica gli esiti** delle predizioni (rendimento reale, alpha vs SPY) | `feedback_loop` |
| 3 | **Post-mortem tecnico** degli errori | `feedback_loop` |
| 4 | Aggiorna le distribuzioni **Beta bayesiane** dei componenti per regime | `bayesian_updater` |
| 5 | Statistiche di successo per **pattern × settore × regime** | `pattern_tracker` |
| 6 | Ricalibra le **soglie per settore** (RSI, volume, ADX) | `sector_calibrator` |
| 7 | **Calibra le fasce di confidence** | `confidence_calibrator` |
| 8 | Aggiorna l'**impatto e l'affidabilità delle fonti news** | `news_tracker` |
| 9 | Aggiorna la **Q-table** (reinforcement learning) | `rl_agent` |
| 10 | Etichetta i feature vector e la **memoria episodica** | `meta_learner`, `episode_memory` |
| 11 | Addestra il **meta-modello** (regressione logistica, almeno 50 campioni) | `meta_learner` |
| 12 | **Drift detection** (test KS sull'alpha: 30 giorni vs 90, p < 0,05) e reset dei pesi se serve | `drift_detector` |
| 13 | Etichetta le **feature ML** (orizzonte 1 e 3 giorni) | `feature_extractor` |
| 14 | Addestra **LightGBM** (almeno 150 campioni) | `ml_classifier` |
| 15 | **Walk-forward validation** (train 252 giorni, test 21) | `walk_forward` |
| + | Aggiorna gli esiti dei pattern e ricalcola i boost | `src/pattern_tracker`, `src/pattern_optimizer` |

Alla fine invia su Telegram un riepilogo: predizioni verificate, meta-modello addestrato, AUC di LightGBM, esito del walk-forward, drift rilevato.

### Regimi di mercato

`learning/regime_detector.py` (VIX + rendimento dell'S&P 500 a 20 giorni):

| Regime | Condizione |
|---|---|
| 💀 `crash` | VIX ≥ 35 |
| 🐻 `bear` | VIX ≥ 25 e S&P 500 a 20 giorni < 0 |
| 🔥 `bull_hot` | VIX < 20 e S&P 500 a 20 giorni > +5% |
| 🐂 `bull` | S&P 500 a 20 giorni > 0 e VIX < 25 |
| ↔️ `sideways` | tutti gli altri casi |

Il regime è in cache per 6 ore e condiziona pesi bayesiani, confidence, stato RL e messaggi.

### Moduli di `learning/`

| Modulo | Tecnica | Ruolo |
|---|---|---|
| `db.py` | SQLite (connessione singleton) | Crea e gestisce le 20 tabelle |
| `feedback_loop.py` | Verifica con yfinance | Esiti: `overperform`, `hit`, `underperform`, `miss_direction`, `miss_total` |
| `bayesian_updater.py` | Distribuzione Beta(α, β) | Pesi dei componenti per regime (prior uniforme) |
| `confidence_calibrator.py` | Calibrazione empirica | Fasce high, medium, low corrette per regime e settore |
| `meta_learner.py` | Regressione logistica in numpy (12 feature) | Probabilità di vittoria di ogni predizione |
| `feature_extractor.py` | 42 feature senza data leakage | Input per LightGBM |
| `ml_classifier.py` | LightGBM + calibrazione isotonica, TimeSeriesSplit | P(guadagno ≥ 1,5% in 1 giorno). Fallback sul meta-learner |
| `walk_forward.py` | Validazione out-of-sample a finestre mobili | Dice se il modello ha un edge reale |
| `weight_optimizer.py` | CMA-ES (obiettivo: Sharpe, almeno 100 esiti) | Pesi ottimali dell'Elite Scorer |
| `rl_agent.py` | Q-learning (α 0,1 · γ 0,9 · ε 0,1) | Stato = regime × fascia di score (55/65/75) → azione `skip`, `watch` o `alert` |
| `episode_memory.py` | k-NN con similarità coseno (k = 5) | Stima l'esito cercando setup storici simili |
| `drift_detector.py` | Test di Kolmogorov-Smirnov in numpy | Rileva quando il mercato cambia e i pesi non funzionano più |
| `regime_detector.py` | Regole su VIX e S&P 500 | 5 regimi |
| `sector_calibrator.py` | Statistiche per settore | Soglie RSI, volume e ADX per settore |
| `pattern_tracker.py` | Win rate per pattern | Moltiplicatori per pattern × settore × regime |
| `news_tracker.py` | Impatto delle news sull'alpha | Peso di affidabilità per ogni fonte RSS |

### Ottimizzazione dei pattern (`src/pattern_optimizer.py`)

Ogni giorno il Digest analizza i top 50 ticker con tutti e 4 i profili e salva il risultato in `data/pattern_history/AAAA-MM-GG.json`. Di notte gli esiti vengono confrontati con i prezzi reali e ogni coppia (pattern, profilo) riceve un boost:

```text
boost = clip(0,3 + win_rate × 1,4 ; 0,40 ; 2,00)
  30% → ×0,72   ·   50% → ×1,00   ·   60% → ×1,14   ·   75% → ×1,35
```

I boost vengono applicati da `detect_all_patterns()` a ogni nuovo chart.

---

## ⚙️ Installazione

### Requisiti

- **Python 3.10 o superiore** (sviluppato e testato su Python 3.13, Windows)
- Un bot Telegram creato con [@BotFather](https://t.me/BotFather) e il tuo `chat_id`
- *(opzionale)* Una chiave [OpenRouter](https://openrouter.ai) per l'analisi AI

### Setup

```bash
git clone https://github.com/DennisEmp/MarketBotV2.git
cd MarketBotV2

python -m venv venv
# Windows
venv\Scripts\activate
# Linux / macOS
source venv/bin/activate

pip install -r requirements.txt
```

### Dipendenze

| Pacchetto | Uso | Obbligatorio |
|---|---|:---:|
| `python-telegram-bot` ≥ 20 | Bot, polling, tastiere inline | ✅ |
| `APScheduler` 3.x | Scheduling dei job | ✅ |
| `yfinance`, `pandas`, `numpy` | Dati OHLCV e calcoli | ✅ |
| `pandas-ta` | Indicatori tecnici | ✅ |
| `matplotlib`, `mplfinance`, `squarify`, `plotly` | Chart e heatmap | ✅ |
| `requests`, `lxml` | Liste dei ticker (Wikipedia, NASDAQ), Fear & Greed | ✅ |
| `python-dotenv`, `pytz` | Configurazione e fuso orario | ✅ |
| `openai` | Client compatibile con OpenRouter per il commento AI | ✅ |
| `feedparser` | RSS dell'Agente News | ✅ per `news_agent.py` |
| `lightgbm`, `scikit-learn` | Classificatore ML e walk-forward | ➖ fallback automatico |
| `cma` | Ottimizzazione CMA-ES dei pesi Elite | ➖ fallback ai pesi default |
| `praw`, `tweepy` | Reddit e X per l'Agente News | ➖ |

---

## 🔐 Configurazione (.env)

Crea un file `.env` nella root del progetto (**non va mai committato**, vedi [Sicurezza](#-sicurezza)):

```dotenv
# ── Telegram (obbligatori) ─────────────────────────
TELEGRAM_TOKEN=123456789:AAxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
CHAT_ID=123456789
TELEGRAM_CHAT_ID=123456789

# ── Analisi AI (opzionale) ─────────────────────────
OPENROUTER_API_KEY=sk-or-v1-xxxxxxxxxxxxxxxx

# ── Agente News (opzionali) ────────────────────────
REDDIT_CLIENT_ID=
REDDIT_CLIENT_SECRET=
REDDIT_USER_AGENT=MarketBot/1.0
TWITTER_BEARER_TOKEN=

# ── Windows: emoji nei log ─────────────────────────
PYTHONIOENCODING=utf-8
```

| Variabile | Usata da | Note |
|---|---|---|
| `TELEGRAM_TOKEN` | tutto | Senza questa variabile il programma si ferma all'avvio |
| `CHAT_ID` | `src/sender.py` (tutti i messaggi automatici) | Obbligatoria |
| `TELEGRAM_CHAT_ID` | Daily Digest, bot handler | **Stesso valore** di `CHAT_ID` |
| `OPENROUTER_API_KEY` | `ai_analyst.py`, `ai_commentary.py` | Senza chiave i bottoni AI mostrano un avviso |
| `REDDIT_*` | `news_agent.py` | Se mancano, Reddit viene saltato |
| `TWITTER_BEARER_TOKEN` | `news_agent.py` | Se manca, X viene saltato |

> [!TIP]
> Per trovare il tuo `chat_id` scrivi un messaggio al bot e apri `https://api.telegram.org/bot<TOKEN>/getUpdates`: è il campo `message.chat.id`.

---

## ▶️ Avvio e comandi

| Comando | Cosa avvia |
|---|---|
| `python main.py` | **Produzione**: scheduler con tutti i job + bot interattivo |
| `python bot.py` | Solo il bot interattivo (chart, schede, AI), senza job pianificati |
| `python run_full_test.py` | **Test end-to-end** in 8 step con output su Telegram (circa 10-15 minuti) |
| `python news_agent.py` | Agente 1: aggiorna il contesto macro |
| `python predictive_agent.py` | Solo il Predictive Agent |
| `python elite_agent.py` | Elite: pre-market se lanciato prima delle 14:00, altrimenti post-open |
| `python murphy_agent.py` | Solo il Murphy Agent |
| `python alert_agent.py` | Invia la top 20 del Predictive con schede dettagliate (modulo legacy) |
| `python test_run.py` | Test della pipeline di base (dati, macro, screener, chart) |
| `python wiki_test.py` | Verifica che lo scraping delle liste da Wikipedia funzioni |

Su Windows con il virtualenv: `venv\Scripts\python main.py`.

**Step di `run_full_test.py`:** 1) heatmap pre-market → 2) screener (usa la cache se ha meno di 3 ore) → 3) Predictive → 4) Murphy → 5) Elite su 50 ticker → 6) Daily Digest → 7) health check del Supervisor → 8) ciclo di learning.

> [!IMPORTANT]
> Telegram consente **un solo processo in polling per token**. Non avviare `main.py` e `bot.py` insieme: il secondo riceverebbe errori `Conflict`, che il bot ignora in silenzio.

---

## 🗂 Struttura del progetto

```text
MarketBotV2/
├── main.py                    # Entry point produzione: bot (thread) + scheduler (asyncio)
├── bot.py                     # Solo bot Telegram in polling
├── news_agent.py              # Agente 1: news macro, social, knowledge base
├── predictive_agent.py        # Agente 2: predizione bullish 1-3 giorni + short + auto-learning
├── elite_agent.py             # Elite: pre-market e post-open
├── murphy_agent.py            # Murphy: ranking analisi tecnica classica
├── alert_agent.py             # Agente 3 (legacy): invio top 20 predittiva
├── supervisor_agent.py        # Health check, recovery, track record, report settimanale
├── learning_orchestrator.py   # Unico punto d'ingresso verso il sistema di learning
├── run_full_test.py           # Test end-to-end 8 step
├── test_run.py                # Test pipeline base
├── wiki_test.py               # Test scraping Wikipedia
├── MarketBot_Documentazione.html   # Documentazione tecnica (HTML)
├── MarketBot_Guida_Utente.html     # Guida utente (HTML)
│
├── src/
│   ├── config.py              # .env, timezone, ETF della heatmap, ticker macro
│   ├── scheduler.py           # Tutti i job e gli orari
│   ├── bot_handler.py         # Comandi, callback, tastiere inline
│   ├── sender.py              # Invio testo e foto con retry e split oltre 4096 caratteri
│   ├── notifier.py            # Wrapper sincrono di invio
│   ├── fetcher.py             # Mercati, macro, Fear & Greed, Put/Call, Cu/Au, earnings, calendario
│   ├── heatmap.py             # Heatmap treemap
│   ├── messages.py            # Template dei messaggi pre-market, Wall Street, recap, macro
│   ├── universe_manager.py    # Cache settimanale dei ticker liquidi
│   ├── us_universe.py         # S&P 500/400/600 + lista curata
│   ├── blacklist.py           # Ticker non validi + recupero notturno
│   ├── screener.py            # Screener momentum long/short + link TradingView
│   ├── technical_analysis.py  # Analisi tecnica profonda (10 indicatori, bull/bear score)
│   ├── pattern_detector.py    # 15 detector + 4 profili agente
│   ├── chart_pattern.py       # Chart a 4 pannelli per il bot
│   ├── chart_generator.py     # Chart semplice (pipeline v1)
│   ├── elite_scorer.py        # Weinstein, O'Neil, Minervini, Wyckoff, Livermore, Williams, Raschke, Elder, ORB, VWAP
│   ├── microstructure_features.py  # CMF, TSI, Efficiency Ratio, Amihud
│   ├── mtf_analysis.py        # Bias multi-timeframe settimanale, giornaliero, 4h
│   ├── regime_features.py     # Regime esteso + moltiplicatori per tipo di setup
│   ├── murphy_ranking.py      # Motore di scoring Murphy
│   ├── murphy_telegram.py     # Messaggi Murphy (legacy)
│   ├── daily_digest.py        # Digest unificato + scheda dettaglio ticker
│   ├── unified_top25.py       # Ranking unificato + Short Top 20
│   ├── realtime_alerts.py     # Alert ogni 5 minuti con soglie ATR
│   ├── ai_analyst.py          # Sintetizzatore e Avvocato del Diavolo (LLM)
│   ├── ai_commentary.py       # Commento AI di mercato (disattivato)
│   ├── pattern_tracker.py     # Scan giornaliero pattern + accuratezza per profilo
│   ├── pattern_optimizer.py   # Boost appresi per i pattern
│   ├── track_record.py        # Track record ufficiale dei pick
│   └── learning_reporter.py   # Report settimanale del learning
│
├── learning/
│   ├── db.py                  # Schema SQLite
│   ├── feedback_loop.py       # Verifica degli esiti
│   ├── bayesian_updater.py    # Pesi Beta per regime
│   ├── confidence_calibrator.py
│   ├── meta_learner.py        # Regressione logistica
│   ├── feature_extractor.py   # 42 feature
│   ├── ml_classifier.py       # LightGBM
│   ├── walk_forward.py        # Validazione out-of-sample
│   ├── weight_optimizer.py    # CMA-ES
│   ├── rl_agent.py            # Q-learning
│   ├── episode_memory.py      # k-NN
│   ├── drift_detector.py      # Test KS
│   ├── regime_detector.py     # 5 regimi
│   ├── sector_calibrator.py
│   ├── pattern_tracker.py
│   └── news_tracker.py
│
└── data/                      # Output runtime (vedi sotto)
```

---

## 📁 File generati in `data/`

La cartella viene creata in automatico al primo avvio. Al primo lancio di `main.py`, se la cache dell'universo non esiste, il primo agente della mattina la costruisce (5-10 minuti).

| File | Prodotto da | Letto da |
|---|---|---|
| `liquid_cache.json` | `universe_manager` (domenica) | tutti gli agenti |
| `blacklist.json` | screener, `blacklist` | `universe_manager`, screener |
| `agent1_output.json` | `news_agent.py` | Predictive, Murphy |
| `agent1_knowledge.json` | `news_agent.py` | `news_agent.py` |
| `elite_premarket.json` | Elite (09:05) | Digest, bot, Elite post-open, Supervisor |
| `elite_postopen.json` | Elite (15:45) | — |
| `screener_top10.json` | Screener (09:15) | Digest, bot, Supervisor |
| `screener_short20.json` | Screener short (09:15) | Short Top 20 |
| `predictive_top100.json` | Predictive (09:30) | Digest, bot, Supervisor, `alert_agent` |
| `top10_bullish.json` | Predictive | — |
| `predictive_short20.json` | Predictive | Short Top 20 |
| `predictive_learning.json` | Predictive | Predictive (pesi adattivi) |
| `murphy_top20.json` | Murphy (09:45) | Digest, bot, Supervisor |
| `daily_digest.json` | Digest (10:15) | bot (schede ticker) |
| `optimized_weights.json` | CMA-ES (domenica) | Elite Scorer |
| `meta_model.json` | meta-learner | `enrich_prediction` |
| `pattern_history/AAAA-MM-GG.json` | scan pattern del Digest | `pattern_tracker`, `/accuracy` |
| `pattern_history/accuracy.json` | `pattern_tracker` | `/accuracy` |
| `pattern_history/learned_weights.json` | `pattern_optimizer` | `detect_all_patterns` |
| `learning.db` | learning, Supervisor | learning, Supervisor, Digest |
| `*.log` | runtime e test | — |

---

## 🗄️ Database `learning.db`

SQLite creato automaticamente da `learning/db.py`. Le tabelle, per area:

| Area | Tabelle |
|---|---|
| **Predizioni ed esiti** | `predictions`, `outcomes`, `technical_postmortem`, `error_patterns` |
| **Pesi e calibrazione** | `signal_weights`, `pattern_stats`, `sector_calibration`, `confidence_calibration`, `weight_opt_history` |
| **Contesto** | `regime_history`, `news_impact`, `drift_log` |
| **Machine learning** | `meta_features`, `ml_features`, `wf_results`, `episode_memory`, `q_table` |
| **Supervisor** | `agent_health`, `daily_picks_log`, `supervisor_weekly_stats` |

---

## 🔒 Sicurezza

- **`.env` non va mai committato.** Il repository include un `.gitignore` che lo esclude insieme a `__pycache__/`, ai database e ai log.
- **I log contengono il token del bot.** La libreria `httpx`, a livello INFO, scrive l'URL completo di ogni chiamata a Telegram (`/bot<TOKEN>/getUpdates`). Per evitarlo, aggiungi dopo `logging.basicConfig(...)` in `main.py` e `bot.py`:

  ```python
  logging.getLogger("httpx").setLevel(logging.WARNING)
  ```

- Se un token o una chiave finiscono in un commit pubblico, **vanno revocati subito** (BotFather → *Revoke current token*, OpenRouter → *Keys*). Cancellarli con un nuovo commit non basta, perché restano nella cronologia di git.

---

## 🚧 Stato dei moduli e limiti noti

**Attivi nel flusso giornaliero:** Elite, Predictive, Murphy, Screener, Daily Digest, Short Top 20, Supervisor, alert real-time, heatmap, bot interattivo, learning notturno e settimanale.

**Presenti ma non pianificati:**

| Modulo | Stato |
|---|---|
| `news_agent.py` (Agente 1) | Va lanciato a mano. Senza un run recente, Predictive lavora con macro neutra |
| `alert_agent.py` | `job_alert_agent` è definito ma non pianificato: sostituito dal Daily Digest |
| `send_unified_top25()`, `send_murphy_top20()` | Importati ma non pianificati (legacy, sostituiti dal Digest) |
| `ai_commentary.py` | Commentato nel job pre-market |
| `chart_generator.py`, `test_run.py` | Pipeline della prima versione |

**Limiti noti:**

- **Watchlist real-time**: la parte dinamica legge `data/unified_top25.json`, che nessun job pianificato genera. Di fatto vengono monitorati solo i 10 asset base.
- **Report walk-forward settimanale**: `run_weekly_optimization()` usa `run_until_complete()` dentro un event loop già attivo. Il report walk-forward della domenica non parte (l'eccezione viene gestita), mentre l'ottimizzazione CMA-ES funziona.
- **Orari degli alert**: il cron `hour="14-22", minute="*/5"` gira dalle 14:00 alle 22:55, mentre i commenti nel codice indicano 14:30–22:30.
- **Solo USA**: alcuni commenti parlano di un universo globale (~50k ticker), ma l'implementazione attuale usa solo l'universo USA (S&P 1500 + lista curata).
- **Rate limit di yfinance**: le richieste sono in batch con pause, ma nei giorni di traffico alto alcuni ticker possono mancare. I ticker problematici finiscono in blacklist e vengono ricontrollati di notte.
- **Il learning ha bisogno di storico**: meta-modello (50 esiti), CMA-ES (100) e LightGBM (150) si attivano solo quando ci sono abbastanza esiti verificati. Fino ad allora valgono i pesi di default.

---

<div align="center">

**MarketBot V2** · sviluppato da [DennisEmp](https://github.com/DennisEmp)

*Strumento di analisi a scopo personale e didattico. Non costituisce consulenza finanziaria né sollecitazione all'investimento.*

</div>
