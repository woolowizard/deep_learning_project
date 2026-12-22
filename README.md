# Deep Learning Project — CheXpert

Esperimenti di classificazione multilabel di radiografie toraciche sul dataset
CheXpert, con un Vision Transformer (ViT-B/16) e 14 etichette.

Gli esperimenti sono stati eseguiti su **Google Colab**, usando **Google Drive**
per conservare il dataset, i checkpoint e i risultati tra sessioni diverse.
Le istruzioni seguenti descrivono questa modalità di esecuzione.

## File del progetto

| File | Funzione |
| --- | --- |
| `vision_transofmer/vit_experiments.ipynb` | Training da zero o con pesi preaddestrati e valutazione sul test set. |
| `vision_transofmer/config.yaml` | Configurazione degli iperparametri e della modalità di esecuzione. |
| `vision_transofmer/vit_cutoff_optimality.ipynb` | Scelta delle soglie sulla validation e confronto delle metriche sul test set. |

La cartella `resnet50/` è attualmente vuota: queste istruzioni riguardano il ViT.
Dataset e risultati degli esperimenti non sono inclusi nel repository.

## 1. Preparare Google Colab e Drive

1. Aprire `vision_transofmer/vit_experiments.ipynb` in Google Colab.
2. Selezionare un runtime con **GPU** per il training.
3. Caricare il file `vision_transofmer/config.yaml` nel filesystem della sessione
   Colab, in modo che sia disponibile come `/content/config.yaml`.
4. Eseguire la prima cella del notebook: installa le dipendenze aggiuntive e
   monta Google Drive in `/content/drive`. Autorizzare l'accesso al proprio Drive.

La cella iniziale installa `datasets`, `transformers`, `pyyaml`, `pandas`,
`matplotlib` e `scikit-learn`. Il notebook usa anche PyTorch, torchvision e NumPy
presenti nell'ambiente Colab; torchvision deve supportare `transforms.v2`.

I percorsi usati sono:

| Percorso | Contenuto |
| --- | --- |
| `/content/config.yaml` | Configurazione caricata nella sessione. |
| `/content/chexpert` | Copia locale del dataset usata per il training. |
| `/content/drive/MyDrive/datasets/chexpert` | Copia persistente del dataset su Drive. |
| `/content/drive/MyDrive/ViT_results` | Checkpoint, configurazioni, tabelle e grafici. |

Le cartelle sotto `/content` sono temporanee: dopo il reset della sessione
occorre ricaricare il file YAML e rieseguire le celle. I file su Drive restano
disponibili. Servono spazio sufficiente sia su Drive sia nel disco del runtime
e una connessione per installare le dipendenze e scaricare i dati o i pesi.

## 2. Configurare e avviare un esperimento

**Nell'ultima cella di `vit_experiments.ipynb`, sostituire il codice presente
con il seguente.** Il notebook cerca attualmente `config_simple.yaml`, mentre
il file fornito nel repository si chiama `config.yaml`.

```python
config_path = Path("/content/config.yaml")
settings = yaml.safe_load(config_path.read_text(encoding="utf-8"))
cfg = SimpleNamespace(**settings, project_dir=Path("/content"))

cfg.results_root = "/content/drive/MyDrive/ViT_results"
cfg.drive_dataset = "/content/drive/MyDrive/datasets/chexpert"
cfg.dataset_path = "/content/chexpert"

model, results_dir = main(cfg)
```

Questi percorsi sovrascrivono `results_root` e `dataset_path` del file YAML.
Se si usa una struttura diversa su Drive, modificarli in questa cella.

Prima dell'esecuzione, impostare nel file YAML:

| Parametro | Significato |
| --- | --- |
| `experiment_name` | Nome univoco della nuova esecuzione. |
| `mode` | `train` per addestrare e poi valutare; `test` per valutare pesi già salvati. |
| `pretrained` | `false` per partire da zero; `true` per inizializzare il backbone con `hf_model`. |
| `epochs` | Numero massimo complessivo di epoche. |
| `head_epochs` | Con `pretrained: true`, epoche iniziali dedicate alla sola testa. Usare `0` per addestrare subito tutto il modello. |
| `head_lr`, `lr` | Learning rate della fase dedicata alla testa e della fase sull'intero modello. |
| `optimizer` | `Adam` oppure `AdamW`. |
| `scheduler` | `none` oppure `cosine`; `warmup_fraction` controlla l'eventuale warmup. |
| `patience` | Pazienza dell'early stopping sulla validation loss. |
| `batch_size` | Dimensione del batch; ridurla se la memoria GPU non basta. |
| `seed`, `split_seed` | Seed dell'esecuzione e della suddivisione per paziente. |
| `device` | `auto` seleziona CUDA se disponibile, altrimenti CPU. |

**Attenzione alla configurazione inclusa:** contiene `pretrained: false`,
anche se `experiment_name` contiene la parola `pretrained`. Il comportamento
dipende dal valore booleano, non dal nome dell'esperimento.

Per un nuovo training da zero, ad esempio, modificare queste voci lasciando
gli altri parametri nel file:

```yaml
experiment_name: vit_scratch_adam_lr1e-4
pretrained: false
mode: train
debug: false
```

Per un training con pesi preaddestrati:

```yaml
experiment_name: vit_pretrained_adam_lr1e-4
pretrained: true
hf_model: google/vit-base-patch16-224
epochs: 30
head_epochs: 5
mode: train
debug: false
```

Nel secondo esempio vengono pianificate fino a 5 epoche sulla sola testa e
25 sull'intero modello. L'early stopping può interrompere ciascuna fase prima.
Gli esempi mostrano come selezionare le modalità; per riprodurre una specifica
esecuzione usare tutti gli iperparametri del relativo `config.json` salvato.

Eseguire tutte le celle del notebook nell'ordine, fino alla cella finale.
Alla prima esecuzione, se il dataset non è già presente, il notebook scarica
`danjacobellis/chexpert` tramite Hugging Face Datasets e ne salva una copia su
Drive con `save_to_disk`. Nelle sessioni successive copia il dataset da Drive
al disco locale. Non è richiesta la preparazione manuale di immagini e CSV.

Il notebook usa lo split `train` del dataset scaricato e lo suddivide per
**paziente**, circa 80% training, 10% validation e 10% test. Le immagini sono
convertite in RGB e ridimensionate a 224 × 224; media e deviazione standard
sono calcolate solo sul training set. Le etichette incerte sono trattate come
positive secondo la policy **U-Ones**.

## 3. Recuperare i risultati

Ogni esecuzione salva i file in:

```text
/content/drive/MyDrive/ViT_results/
└── <from_scratch oppure pretrained>/
    └── <experiment_name>/
        ├── config.json
        ├── dataset_stats.json
        ├── weights/
        ├── tables/
        └── plots/
```

- `config.json` contiene la configurazione dell'esperimento;
  `dataset_stats.json` contiene statistiche di normalizzazione e hash dello split.
- `weights/` contiene i pesi migliori (`*_best.pth`) e lo stato dell'ultima
  epoca completata (`*_latest.pth`) per ciascuna fase.
- `tables/` contiene lo storico del training, i riepiloghi delle fasi,
  `classification_report.csv`, `test_metrics.json` e `test_checkpoint.json`.
- `plots/` contiene le curve di training, le curve ROC, le metriche per classe
  e le matrici di confusione.

Al termine del training il modello migliore dell'ultima fase viene valutato
automaticamente sul test set con soglia 0,5.

Ogni nuovo training richiede un nome di esperimento diverso nella stessa
categoria: il notebook rifiuta di sovrascrivere una cartella esistente.
I checkpoint sono salvati al termine delle epoche, ma **la ripresa automatica
di un training interrotto non è implementata**.

## 4. Valutare un modello già addestrato

1. Rendere disponibile sul proprio Drive la cartella dell'esperimento completa
   di configurazione, statistiche e pesi, oltre alla copia del dataset.
2. Usare nel YAML lo stesso `experiment_name`, gli stessi iperparametri e seed
   del training, cambiando `mode` in `test`.
3. Verificare che i percorsi della cella finale puntino al dataset e alla
   cartella dei risultati corretti, quindi eseguire il notebook nell'ordine.

Il notebook carica `finetune_best.pth` per gli esperimenti con fase iniziale
sulla testa e successivo fine-tuning, oppure `full_best.pth` per quelli con
un'unica fase. Controlla la compatibilità della configurazione e dello split
con i dati salvati durante il training.

## 5. Confrontare soglia fissa e soglie ottimali

Dopo aver completato almeno un training:

1. Aprire `vision_transofmer/vit_cutoff_optimality.ipynb` in Colab.
2. Eseguire la prima cella per installare le dipendenze e montare Drive.
3. Nella sezione **Import e percorsi**, impostare `RESULTS_ROOT` e
   `DATASET_PATH` sui percorsi effettivi. `DATASET_PATH` deve puntare alla
   copia salvata con Hugging Face `save_to_disk`, non a una cartella di immagini.
4. Modificare `RUNS` indicando le cartelle degli esperimenti da valutare.
   Si può lasciare una sola voce; i nomi precompilati sono esempi da adattare.
5. Eseguire tutte le celle nell'ordine.

Questo notebook non esegue training. Sceglie una soglia per classe
massimizzando F1 **sulla validation**, poi confronta sul test la soglia fissa
0,5 con quelle selezionate. Richiede gli stessi dati e split del training.

I risultati sono salvati nelle sottocartelle `tables/cutoff_collega/` e
`plots/cutoff_collega/` di ogni esperimento. Le tabelle di confronto complessive
si trovano in `ViT_results/cutoff_comparison/`.

## Note per la riproducibilità

Conservare insieme dataset, `config.json`, `dataset_stats.json` e checkpoint
di ogni esperimento. Per confrontare modelli sugli stessi esempi usare lo
stesso dataset e lo stesso `split_seed`. `debug: true` usa un sottoinsieme
ridotto e salva in categorie con suffisso `_debug`: per gli esperimenti
completi lasciare `debug: false`.

Il repository non specifica versioni bloccate delle librerie o il tipo di GPU
usato nelle esecuzioni originali. I seed sono impostati dal notebook, ma
risultati numericamente identici non sono garantiti tra ambienti diversi.

