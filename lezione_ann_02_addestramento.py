
# ============================================================
# LEZIONE ANN 02 - CONVOLUZIONI E PRIMA CNN CON KERAS
# Dataset: Flowers
# Classi: daisy, dandelion, roses, sunflowers, tulips
# ============================================================


# ============================================================
# 0. IMPORT
# ============================================================

# NumPy serve per lavorare con matrici, array e operazioni numeriche.
import numpy as np

# Path permette di costruire e gestire percorsi di file e cartelle.
from pathlib import Path

# TensorFlow è il framework che utilizziamo per costruire e addestrare
# la rete neurale. Keras è l'interfaccia ad alto livello di TensorFlow.
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import (
    Input,
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense,
    Dropout,
    Rescaling
)
from tensorflow.keras.callbacks import EarlyStopping

# Matplotlib serve per creare e salvare i grafici.
import matplotlib.pyplot as plt


# ============================================================
# 1. CALCOLO BATCH E ITERATION
# ============================================================

# Prima di lavorare con le fotografie, facciamo un esempio numerico.
# Immaginiamo di avere 600 immagini e di passarne 100 alla rete per volta.
numero_immagini_demo = 600
batch_size_demo = 100
epochs_demo = 3

# Una epoch è un passaggio completo su tutte le immagini di training.
# Con 600 immagini e 100 immagini per batch abbiamo 6 batch per epoch.
batch_per_epoch = numero_immagini_demo // batch_size_demo

# A ogni batch completato, durante il normale addestramento,
# l'ottimizzatore aggiorna i pesi della rete.
# Quindi: 6 batch x 3 epoch = 18 aggiornamenti.
iteration_totali = batch_per_epoch * epochs_demo

print("\n" + "=" * 60)
print("CALCOLO BATCH E ITERATION")
print("=" * 60)
print("Numero immagini:", numero_immagini_demo)
print("Batch size:", batch_size_demo)
print("Epoch:", epochs_demo)
print("Batch per Epoch:", batch_per_epoch)
print("Iteration totali:", iteration_totali)


# ============================================================
# 2. CONVOLUZIONE MANUALE
# ============================================================

# Creiamo una piccola immagine in scala di grigi.
# Ogni numero rappresenta il valore di un pixel.
immagine = np.array([
    [1, 2, 0],
    [0, 1, 3],
    [2, 1, 0]
])

# Il kernel è un piccolo filtro che facciamo scorrere sull'immagine.
# In questo esempio il filtro è una matrice 2x2.
kernel = np.array([
    [1, 0],
    [0, -1]
])

print("\n" + "=" * 60)
print("IMMAGINE ORIGINALE E KERNEL")
print("=" * 60)
print("\nImmagine:")
print(immagine)
print("\nKernel:")
print(kernel)

# Un kernel 2x2 può occupare quattro posizioni in un'immagine 3x3.
# Per ogni posizione:
# 1. estraiamo una porzione 2x2 dell'immagine;
# 2. moltiplichiamo ogni elemento per il valore corrispondente del kernel;
# 3. sommiamo tutti i prodotti e otteniamo un solo numero.
porzioni = [
    ("Prima posizione", immagine[0:2, 0:2]),
    ("Seconda posizione", immagine[0:2, 1:3]),
    ("Terza posizione", immagine[1:3, 0:2]),
    ("Quarta posizione", immagine[1:3, 1:3])
]

risultati_manual = []

for nome_posizione, porzione in porzioni:
    prodotto = porzione * kernel
    risultato = np.sum(prodotto)
    risultati_manual.append(risultato)

    print(f"\n{nome_posizione}:")
    print("Porzione analizzata:")
    print(porzione)
    print("Prodotto elemento per elemento:")
    print(prodotto)
    print("Somma dei prodotti:", risultato)

# I quattro risultati diventano i quattro valori di una nuova matrice.
# Questa matrice viene chiamata Feature Map.
feature_map_manual = np.array(risultati_manual).reshape(2, 2)

print("\nFeature Map manuale:")
print(feature_map_manual)


# ============================================================
# 3. CONVOLUZIONE AUTOMATICA - STRIDE 1
# ============================================================

# Stride indica di quanti pixel si sposta il kernel a ogni passaggio.
# Con stride=1 il filtro avanza di una posizione per volta.
stride = 1

# Calcoliamo quante posizioni può occupare il kernel.
# Formula senza padding:
# (dimensione immagine - dimensione kernel) // stride + 1.
altezza_output = (
    (immagine.shape[0] - kernel.shape[0]) // stride
) + 1

larghezza_output = (
    (immagine.shape[1] - kernel.shape[1]) // stride
) + 1

# Creiamo una matrice vuota in cui scriveremo i risultati.
feature_map_auto = np.zeros((altezza_output, larghezza_output))

print("\n" + "=" * 60)
print("CONVOLUZIONE AUTOMATICA - STRIDE 1")
print("=" * 60)
print("Dimensioni immagine:", immagine.shape)
print("Dimensioni Kernel:", kernel.shape)
print("Stride:", stride)
print("Dimensioni output:", feature_map_auto.shape)

# I due cicli percorrono tutte le posizioni valide del kernel.
# r indica la riga e c indica la colonna.
for r in range(altezza_output):
    for c in range(larghezza_output):
        # Selezioniamo una porzione dell'immagine grande quanto il kernel.
        # La notazione r:r+altezza prende le righe interessate;
        # c:c+larghezza prende le colonne interessate.
        porzione = immagine[
            r:r + kernel.shape[0],
            c:c + kernel.shape[1]
        ]

        # Moltiplichiamo gli elementi corrispondenti e sommiamo i prodotti.
        prodotto = porzione * kernel
        risultato = np.sum(prodotto)

        # Inseriamo il risultato nella posizione corretta della Feature Map.
        feature_map_auto[r, c] = risultato

        print(f"\nIterazione r={r}, c={c}")
        print("Porzione:")
        print(porzione)
        print("Prodotto:")
        print(prodotto)
        print("Risultato:", risultato)
        print("Feature Map aggiornata:")
        print(feature_map_auto)

print("\nFeature Map automatica finale:")
print(feature_map_auto)


# ============================================================
# 4. CONVOLUZIONE AUTOMATICA - STRIDE 2
# ============================================================

# Ora il kernel si sposta di due pixel per volta.
# Di conseguenza analizza meno posizioni e l'output è più piccolo.
stride = 2

altezza_output = (
    (immagine.shape[0] - kernel.shape[0]) // stride
) + 1

larghezza_output = (
    (immagine.shape[1] - kernel.shape[1]) // stride
) + 1

feature_map_stride2 = np.zeros((altezza_output, larghezza_output))

print("\n" + "=" * 60)
print("CONVOLUZIONE AUTOMATICA - STRIDE 2")
print("=" * 60)
print("Stride:", stride)
print("Dimensioni output:", feature_map_stride2.shape)

for r in range(altezza_output):
    for c in range(larghezza_output):
        # Le coordinate di partenza dipendono dallo stride.
        r_inizio = r * stride
        c_inizio = c * stride

        porzione = immagine[
            r_inizio:r_inizio + kernel.shape[0],
            c_inizio:c_inizio + kernel.shape[1]
        ]

        risultato = np.sum(porzione * kernel)
        feature_map_stride2[r, c] = risultato

        print(f"\nPosizione r={r}, c={c}")
        print("Coordinate iniziali:", r_inizio, c_inizio)
        print("Porzione:")
        print(porzione)
        print("Risultato:", risultato)

print("\nFeature Map finale - Stride 2:")
print(feature_map_stride2)


# ============================================================
# 5. PADDING
# ============================================================

# Il padding aggiunge un bordo intorno all'immagine.
# Qui aggiungiamo un pixel di bordo con valore zero su ogni lato.
# Serve, tra le altre cose, a permettere al filtro di analizzare
# anche le zone vicine ai bordi dell'immagine originale.
immagine_padding = np.pad(
    immagine,
    pad_width=1,
    mode="constant",
    constant_values=0
)

print("\n" + "=" * 60)
print("ESPERIMENTO PADDING")
print("=" * 60)
print("\nImmagine originale:")
print(immagine)
print("\nImmagine con Padding:")
print(immagine_padding)
print("\nDimensioni originali:", immagine.shape)
print("Dimensioni con Padding:", immagine_padding.shape)


# ============================================================
# 6. CONVOLUZIONE CON PADDING
# ============================================================

# Applichiamo lo stesso kernel all'immagine dopo il padding.
# Lo stride rimane 1.
stride = 1

altezza_output = (
    (immagine_padding.shape[0] - kernel.shape[0]) // stride
) + 1

larghezza_output = (
    (immagine_padding.shape[1] - kernel.shape[1]) // stride
) + 1

feature_map_padding = np.zeros((altezza_output, larghezza_output))

print("\n" + "=" * 60)
print("CONVOLUZIONE CON PADDING")
print("=" * 60)
print("Dimensioni immagine:", immagine_padding.shape)
print("Dimensioni Kernel:", kernel.shape)
print("Dimensioni output:", feature_map_padding.shape)

for r in range(altezza_output):
    for c in range(larghezza_output):
        r_inizio = r * stride
        c_inizio = c * stride

        porzione = immagine_padding[
            r_inizio:r_inizio + kernel.shape[0],
            c_inizio:c_inizio + kernel.shape[1]
        ]

        risultato = np.sum(porzione * kernel)
        feature_map_padding[r, c] = risultato

        print(f"\nPosizione r={r}, c={c}")
        print("Porzione:")
        print(porzione)
        print("Risultato:", risultato)

print("\nFeature Map finale con Padding:")
print(feature_map_padding)


# ============================================================
# 7. IMMAGINE RGB - TRE CANALI
# ============================================================

# Le fotografie a colori sono normalmente rappresentate con tre canali:
# 0 = Rosso (Red), 1 = Verde (Green), 2 = Blu (Blue).
# Ogni pixel contiene quindi tre valori, uno per ciascun canale.
immagine_rgb = np.array([
    [[255, 0, 0], [0, 255, 0]],
    [[0, 0, 255], [255, 255, 255]]
])

print("\n" + "=" * 60)
print("ESPERIMENTO IMMAGINE RGB")
print("=" * 60)
print("\nImmagine RGB:")
print(immagine_rgb)
print("\nDimensioni:")
print(immagine_rgb.shape)
print("\nPrimo pixel:")
print(immagine_rgb[0, 0])


# ============================================================
# 8. NORMALIZZAZIONE RGB
# ============================================================

# I pixel di una normale immagine RGB hanno valori da 0 a 255.
# Convertiamo prima i valori in numeri decimali (float32).
immagine_rgb_float = immagine_rgb.astype(np.float32)

# Dividendo ogni valore per 255 otteniamo valori compresi tra 0 e 1.
# Questa operazione è chiamata normalizzazione.
immagine_rgb_normalizzata = immagine_rgb_float / 255.0

print("\n" + "=" * 60)
print("NORMALIZZAZIONE RGB")
print("=" * 60)
print("\nImmagine normalizzata:")
print(immagine_rgb_normalizzata)
print("\nValore minimo:", np.min(immagine_rgb_normalizzata))
print("Valore massimo:", np.max(immagine_rgb_normalizzata))
print("Dimensioni:", immagine_rgb_normalizzata.shape)


# ============================================================
# 9. SEPARAZIONE DEI CANALI RGB
# ============================================================

# Con [:, :, 0] prendiamo tutte le righe, tutte le colonne
# e soltanto il canale rosso.
# L'indice 1 seleziona il verde e l'indice 2 seleziona il blu.
canale_rosso = immagine_rgb[:, :, 0]
canale_verde = immagine_rgb[:, :, 1]
canale_blu = immagine_rgb[:, :, 2]

print("\n" + "=" * 60)
print("SEPARAZIONE CANALI RGB")
print("=" * 60)
print("\nCanale Rosso:")
print(canale_rosso)
print("\nCanale Verde:")
print(canale_verde)
print("\nCanale Blu:")
print(canale_blu)


# ============================================================
# 10. CONVOLUZIONE RGB
# ============================================================

# Quando l'immagine ha tre canali, anche il kernel deve avere
# una profondità di tre: un peso per ogni canale RGB.
# In questo esempio impostiamo pesi diversi da zero soltanto
# sul canale rosso, così osserviamo il contributo di quel canale.
kernel_rgb = np.array([
    [[1, 0, 0], [1, 0, 0]],
    [[1, 0, 0], [1, 0, 0]]
])

# Selezioniamo tutta la piccola immagine 2x2, mantenendo i tre canali.
porzione_rgb = immagine_rgb[0:2, 0:2, :]
prodotto_rgb = porzione_rgb * kernel_rgb
risultato_rgb = np.sum(prodotto_rgb)

print("\n" + "=" * 60)
print("CONVOLUZIONE RGB")
print("=" * 60)
print("\nPorzione RGB:")
print(porzione_rgb)
print("\nKernel RGB:")
print(kernel_rgb)
print("\nProdotto:")
print(prodotto_rgb)
print("\nSomma finale:", risultato_rgb)


# ============================================================
# 11. MAX POOLING
# ============================================================

# Il Max Pooling riduce le dimensioni spaziali di una Feature Map.
# Per ogni blocco 2x2 conserva soltanto il valore massimo.
feature_map_pooling_input = np.array([
    [1, 3, 2, 0],
    [4, 6, 5, 1],
    [7, 2, 8, 3],
    [1, 9, 4, 5]
])

print("\n" + "=" * 60)
print("ESPERIMENTO MAX POOLING")
print("=" * 60)
print("\nFeature Map originale:")
print(feature_map_pooling_input)
print("\nDimensioni:", feature_map_pooling_input.shape)

pool_size = 2
stride = 2

# Calcoliamo le dimensioni della matrice risultante.
altezza_output = (
    (feature_map_pooling_input.shape[0] - pool_size) // stride
) + 1

larghezza_output = (
    (feature_map_pooling_input.shape[1] - pool_size) // stride
) + 1

feature_map_pooling = np.zeros((altezza_output, larghezza_output))

print("\nDimensioni output:", feature_map_pooling.shape)

for r in range(altezza_output):
    for c in range(larghezza_output):
        r_inizio = r * stride
        c_inizio = c * stride

        # Estraiamo il blocco 2x2 che stiamo analizzando.
        blocco = feature_map_pooling_input[
            r_inizio:r_inizio + pool_size,
            c_inizio:c_inizio + pool_size
        ]

        # Conserviamo soltanto il valore più alto del blocco.
        massimo = np.max(blocco)
        feature_map_pooling[r, c] = massimo

        print(f"\nPosizione r={r}, c={c}")
        print("Blocco:")
        print(blocco)
        print("Massimo:", massimo)

print("\nFeature Map finale - Max Pooling:")
print(feature_map_pooling)


# ============================================================
# 12. FLATTEN
# ============================================================

# Prima di arrivare ai livelli Dense, le Feature Map vengono
# trasformate in un vettore monodimensionale.
matrice = np.array([
    [[1, 2, 3], [4, 5, 6]],
    [[7, 8, 9], [10, 11, 12]]
])

print("\n" + "=" * 60)
print("ESPERIMENTO FLATTEN")
print("=" * 60)
print("\nStruttura originale:")
print(matrice)
print("\nDimensioni originali:", matrice.shape)

# flatten() mette tutti i valori in un unico vettore.
vettore = matrice.flatten()

print("\nVettore dopo Flatten:")
print(vettore)
print("\nNuove dimensioni:", vettore.shape)
print("Numero totale di valori:", vettore.size)


# ============================================================
# 13. ONE-HOT ENCODING
# ============================================================

# In questo esempio abbiamo cinque classi, identificate dagli indici 0-4.
numero_classi_demo = 5
etichette_intere = np.array([0, 2, 1, 4, 3])

# np.eye crea una matrice identità 5x5.
# Indicizzandola con le etichette prendiamo la riga corrispondente
# a ogni classe e otteniamo una rappresentazione One-Hot.
# In ogni riga un solo valore è 1 e tutti gli altri sono 0.
etichette_one_hot = np.eye(
    numero_classi_demo,
    dtype=np.float32
)[etichette_intere]

print("\n" + "=" * 60)
print("ESPERIMENTO ONE-HOT ENCODING")
print("=" * 60)
print("\nEtichette originali:")
print(etichette_intere)
print("\nEtichette One-Hot:")
print(etichette_one_hot)
print("\nDimensioni:", etichette_one_hot.shape)


# ============================================================
# 14. SOFTMAX
# ============================================================

# Immaginiamo che la rete abbia prodotto tre punteggi grezzi.
# Softmax li trasforma in valori interpretabili come probabilità,
# la cui somma è pari a 1 (cioè 100%).
punteggi = np.array([2.0, 1.0, 0.1])

esponenziali = np.exp(punteggi)
somma_esponenziali = np.sum(esponenziali)
probabilita = esponenziali / somma_esponenziali

print("\n" + "=" * 60)
print("ESPERIMENTO SOFTMAX")
print("=" * 60)
print("\nPunteggi iniziali:")
print(punteggi)
print("\nEsponenziali:")
print(esponenziali)
print("\nSomma esponenziali:", somma_esponenziali)
print("\nProbabilità:")
print(probabilita)
print("\nSomma probabilità:", np.sum(probabilita))


# ============================================================
# 15. PARTE PRATICA: CNN CON KERAS - FLOWERS DATASET
# ============================================================

print("\n" + "=" * 60)
print("PRIMA CNN CON KERAS - FLOWERS DATASET")
print("=" * 60)

# Impostiamo un seed per rendere gli esperimenti più riproducibili.
# Questo aiuta a mantenere più stabile la sequenza delle operazioni casuali.
seed_dataset = 123
tf.keras.utils.set_random_seed(seed_dataset)


# ============================================================
# 16. INDIVIDUAZIONE DEL DATASET E CARTELLA DEI GRAFICI
# ============================================================

# __file__ rappresenta il percorso di questo script Python.
# resolve().parent individua la cartella in cui si trova il file.
cartella_progetto = Path(__file__).resolve().parent

# Il dataset deve trovarsi in una cartella chiamata flower_photos,
# accanto a questo file Python.
percorso_dataset = cartella_progetto / "flower_photos"

# Creiamo una cartella dedicata ai grafici.
# Se esiste già, viene riutilizzata senza cancellarne il contenuto.
cartella_grafici = cartella_progetto / "grafici"
cartella_grafici.mkdir(parents=True, exist_ok=True)

print("\nCartella progetto:", cartella_progetto)
print("Cartella dataset:", percorso_dataset)
print("Cartella grafici:", cartella_grafici)

# Verifichiamo che il dataset si trovi nel percorso previsto.
# Se manca, interrompiamo il programma indicando dove cercarlo.
if not percorso_dataset.is_dir():
    raise FileNotFoundError(
        f"Dataset non trovato: {percorso_dataset}\n"
        "La cartella flower_photos deve trovarsi accanto al file Python."
    )

print("\nDataset trovato correttamente.")


# ============================================================
# 17. CONTEGGIO DELLE IMMAGINI
# ============================================================

# Elenchiamo le estensioni dei file che consideriamo immagini.
estensioni_immagini = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}

# Il dataset è organizzato in sottocartelle, una per ogni fiore.
# Contiamo i file immagine presenti direttamente nelle sottocartelle.
numero_immagini_dataset = sum(
    1
    for cartella_classe in percorso_dataset.iterdir()
    if cartella_classe.is_dir()
    for file_immagine in cartella_classe.iterdir()
    if file_immagine.suffix.lower() in estensioni_immagini
)

print("\nNumero totale fotografie:", numero_immagini_dataset)


# ============================================================
# 18. CARICAMENTO DEL DATASET
# ============================================================

dimensione_immagine = (64, 64)
batch_size_dataset = 32

print("\nCaricamento delle fotografie...")

dataset_completo = tf.keras.utils.image_dataset_from_directory(
    directory=str(percorso_dataset),

    # Le etichette vengono ricavate automaticamente dai nomi delle cartelle.
    labels="inferred",

    # categorical rappresenta ogni etichetta in formato One-Hot.
    # È coerente con categorical_crossentropy nella compilazione del modello.
    label_mode="categorical",

    # Tutte le immagini vengono ridimensionate a 64x64 pixel.
    image_size=dimensione_immagine,

    # Carichiamo immagini a colori con tre canali RGB.
    color_mode="rgb",

    # None significa che in questa fase non creiamo ancora i batch.
    # Li creeremo dopo aver separato training, validation e test.
    batch_size=None,

    # Non mescoliamo qui le immagini: lo shuffle del training
    # verrà gestito nella pipeline dedicata più avanti.
    shuffle=False
)

# Keras ricava i nomi delle classi dai nomi delle sottocartelle.
# L'ordine viene usato per interpretare correttamente gli indici delle classi.
class_names = dataset_completo.class_names
numero_classi = len(class_names)

print("\nCategorie individuate:")
for indice, classe in enumerate(class_names):
    print(f"{indice} - {classe}")

print("\nNumero categorie:", numero_classi)


# ============================================================
# 19. SUDDIVISIONE TRAINING, VALIDATION E TEST
# ============================================================

# Dividiamo le fotografie in tre gruppi:
# Training (70%): serve per aggiornare i pesi della rete.
# Validation (15%): serve per controllare la generalizzazione durante
# l'addestramento e per monitorare l'Early Stopping.
# Test (15%): serve per la valutazione finale su immagini non usate
# per addestrare o scegliere i pesi del modello.
numero_train = int(numero_immagini_dataset * 0.70)
numero_validation = int(numero_immagini_dataset * 0.15)

# Il test riceve tutte le immagini rimaste, così non perdiamo dati
# a causa degli arrotondamenti delle percentuali.
numero_test = (
    numero_immagini_dataset
    - numero_train
    - numero_validation
)

print("\n" + "=" * 60)
print("SUDDIVISIONE DATASET")
print("=" * 60)
print("\nTraining:", numero_train)
print("Validation:", numero_validation)
print("Test:", numero_test)
print("Totale:", numero_train + numero_validation + numero_test)

# Prima divisione: separiamo il 70% destinato al training.
train_singolo, dati_rimanenti = tf.keras.utils.split_dataset(
    dataset_completo,
    left_size=numero_train,
    shuffle=True,
    seed=seed_dataset
)

# Seconda divisione: dividiamo le immagini rimanenti tra validation e test.
validation_singolo, test_singolo = tf.keras.utils.split_dataset(
    dati_rimanenti,
    left_size=numero_validation,
    shuffle=True,
    seed=seed_dataset
)


# ============================================================
# 20. CREAZIONE DEI BATCH, SHUFFLE E PREFETCH
# ============================================================

# shuffle mescola le immagini del training.
# buffer_size=numero_train permette di mescolare tutto il training set.
# reshuffle_each_iteration=True cambia l'ordine a ogni nuova epoch.
# batch raggruppa le immagini in gruppi da 32.
# prefetch prepara il batch successivo mentre il modello lavora.
train_ds = (
    train_singolo
    .shuffle(
        buffer_size=numero_train,
        seed=seed_dataset,
        reshuffle_each_iteration=True
    )
    .batch(batch_size_dataset)
    .prefetch(tf.data.AUTOTUNE)
)

# Validation e test non vengono mescolati.
# Li raggruppiamo in batch e usiamo prefetch per rendere
# più fluido il caricamento dei dati.
validation_ds = (
    validation_singolo
    .batch(batch_size_dataset)
    .prefetch(tf.data.AUTOTUNE)
)

test_ds = (
    test_singolo
    .batch(batch_size_dataset)
    .prefetch(tf.data.AUTOTUNE)
)


# ============================================================
# 21. CONTROLLO DEL DATASET
# ============================================================

print("\n" + "=" * 60)
print("CONTROLLO DEL DATASET")
print("=" * 60)

# take(1) prende un solo batch dal dataset per verificarne la struttura.
for immagini_batch, etichette_batch in train_ds.take(1):
    print("\nDimensioni immagini:", immagini_batch.shape)
    print("Dimensioni etichette:", etichette_batch.shape)

    # La prima etichetta è One-Hot.
    # argmax restituisce l'indice della posizione che contiene il valore 1.
    indice_classe = int(tf.argmax(etichette_batch[0]).numpy())
    print("\nCategoria prima immagine:", class_names[indice_classe])

    # Controlliamo l'intervallo dei pixel prima della normalizzazione.
    print("Valore minimo pixel:", float(tf.reduce_min(immagini_batch).numpy()))
    print("Valore massimo pixel:", float(tf.reduce_max(immagini_batch).numpy()))


# ============================================================
# 22. COSTRUZIONE ARCHITETTURA CNN
# ============================================================

print("\n" + "=" * 60)
print("COSTRUZIONE ARCHITETTURA CNN")
print("=" * 60)

modello_cnn = Sequential(
    [
        # INPUT: ogni immagine ha altezza 64, larghezza 64 e 3 canali RGB.
        Input(shape=(64, 64, 3), name="immagine_input"),

        # NORMALIZZAZIONE: divide i pixel per 255 e li porta da 0-255 a 0-1.
        # È inserita nel modello, quindi verrà applicata automaticamente
        # sia durante l'addestramento sia durante le successive previsioni.
        Rescaling(1.0 / 255, name="normalizzazione"),

        # PRIMA CONVOLUZIONE:
        # 32 filtri 3x3 imparano caratteristiche visive semplici,
        # come bordi, linee e piccole variazioni di colore.
        # padding="same" mantiene altezza e larghezza.
        # ReLU introduce la non linearità.
        Conv2D(
            filters=32,
            kernel_size=(3, 3),
            padding="same",
            activation="relu",
            name="convoluzione_1"
        ),

        # PRIMO MAX POOLING:
        # riduce altezza e larghezza da 64x64 a 32x32.
        # Il numero di canali rimane 32.
        MaxPooling2D(
            pool_size=(2, 2),
            strides=(2, 2),
            name="max_pooling_1"
        ),

        # SECONDA CONVOLUZIONE:
        # 64 filtri imparano caratteristiche via via più articolate.
        Conv2D(
            filters=64,
            kernel_size=(3, 3),
            padding="same",
            activation="relu",
            name="convoluzione_2"
        ),

        # SECONDO MAX POOLING:
        # riduce le dimensioni spaziali da 32x32 a 16x16.
        MaxPooling2D(
            pool_size=(2, 2),
            strides=(2, 2),
            name="max_pooling_2"
        ),

        # FLATTEN:
        # trasforma le mappe di caratteristiche in un vettore.
        # Il vettore può essere passato ai livelli Dense.
        Flatten(name="flatten"),

        # LIVELLO DENSO:
        # 128 neuroni combinano le caratteristiche estratte dalle convoluzioni.
        Dense(units=128, activation="relu", name="livello_denso"),

        # DROPOUT:
        # durante il training disattiva casualmente il 50% dei neuroni
        # del livello precedente. È una tecnica che aiuta a ridurre l'overfitting.
        Dropout(rate=0.5, name="dropout"),

        # CLASSIFICAZIONE:
        # un neurone per ogni categoria del dataset.
        # Softmax restituisce una probabilità per ogni fiore.
        Dense(
            units=numero_classi,
            activation="softmax",
            name="classificazione"
        )
    ],
    name="cnn_didattica"
)

print("\nArchitettura CNN costruita correttamente.")


# ============================================================
# 23. COMPILAZIONE DEL MODELLO
# ============================================================

modello_cnn.compile(
    # Adam è l'ottimizzatore che aggiorna pesi e bias usando i gradienti.
    optimizer="adam",

    # categorical_crossentropy misura l'errore nella classificazione
    # multiclasse quando le etichette sono in formato One-Hot.
    loss="categorical_crossentropy",

    # Accuracy misura la percentuale di classificazioni corrette.
    metrics=["accuracy"]
)

print("\nModello compilato correttamente.")
print("Optimizer: Adam")
print("Loss: Categorical Crossentropy")
print("Metriche: Accuracy")


# ============================================================
# 24. CONFIGURAZIONE EARLY STOPPING
# ============================================================

early_stopping = EarlyStopping(
    # Monitoriamo la loss calcolata sui dati di validation.
    monitor="val_loss",

    # Se la validation loss non migliora per 5 epoch consecutive,
    # l'addestramento viene interrotto.
    patience=5,

    # Alla fine ripristiniamo i pesi dell'epoch con la val_loss migliore.
    restore_best_weights=True,

    # verbose=1 mostra un messaggio quando il training viene fermato.
    verbose=1
)

print("\nEarly Stopping configurato.")
print("Monitor: val_loss")
print("Patience: 5")
print("Restore best weights: True")


# ============================================================
# 25. RIEPILOGO MODELLO
# ============================================================

print("\n" + "=" * 60)
print("RIEPILOGO ARCHITETTURA CNN")
print("=" * 60)

# summary mostra i livelli della rete, le dimensioni degli output
# e il numero di parametri che il modello deve imparare.
modello_cnn.summary()


# ============================================================
# 26. ADDESTRAMENTO CNN
# ============================================================

print("\n" + "=" * 60)
print("INIZIO ADDESTRAMENTO CNN")
print("=" * 60)

numero_epoche = 20

history = modello_cnn.fit(
    # Dati usati per aggiornare i pesi.
    train_ds,

    # Dati usati per controllare la capacità di generalizzazione.
    validation_data=validation_ds,

    # Numero massimo di epoche: EarlyStopping può fermare prima.
    epochs=numero_epoche,

    # Callback che interrompe il training quando la validation loss
    # non migliora per il numero di epoche indicato in patience.
    callbacks=[early_stopping],

    # Il dataset train_ds è già mescolato nella sua pipeline.
    # Per questo non chiediamo a fit() di mescolarlo nuovamente.
    shuffle=False,

    # Mostra l'avanzamento dell'addestramento.
    verbose=1
)


# ============================================================
# 27. ANALISI DEI RISULTATI DELL'ADDESTRAMENTO
# ============================================================

print("\n" + "=" * 60)
print("RISULTATI ADDESTRAMENTO")
print("=" * 60)

epoche_eseguite = len(history.history["loss"])

# argmin restituisce l'indice della validation loss più bassa.
# Aggiungiamo 1 perché gli indici Python partono da zero,
# mentre il conteggio delle epoche parte da uno.
migliore_epoca = int(np.argmin(history.history["val_loss"])) + 1
migliore_val_loss = min(history.history["val_loss"])

print("\nEpoche eseguite:", epoche_eseguite)
print("Migliore epoca:", migliore_epoca)
print("Migliore Validation Loss:", migliore_val_loss)
print("Training Accuracy ultima epoca:", history.history["accuracy"][-1])
print("Validation Accuracy ultima epoca:", history.history["val_accuracy"][-1])
print("\nNota: le ultime due metriche appartengono all'ultima epoca eseguita.")
print("Early Stopping ha ripristinato i pesi dell'epoca migliore.")


# ============================================================
# 28. GRAFICI DI LOSS E ACCURACY + SALVATAGGIO PNG
# ============================================================

# Costruiamo i numeri delle epoche: 1, 2, 3, ... fino all'ultima.
epoche = range(1, epoche_eseguite + 1)

# Creiamo una figura con due grafici affiancati.
fig, assi = plt.subplots(1, 2, figsize=(13, 5))

# -------------------------
# Grafico della Loss
# -------------------------
assi[0].plot(
    epoche,
    history.history["loss"],
    marker="o",
    label="Training Loss"
)
assi[0].plot(
    epoche,
    history.history["val_loss"],
    marker="o",
    label="Validation Loss"
)

# La linea tratteggiata indica l'epoch con la validation loss più bassa.
assi[0].axvline(
    migliore_epoca,
    linestyle="--",
    label="Epoca migliore"
)
assi[0].set_title("Andamento della Loss")
assi[0].set_xlabel("Epoca")
assi[0].set_ylabel("Loss")
assi[0].set_xticks(list(epoche))
assi[0].legend()
assi[0].grid(True)

# -------------------------
# Grafico dell'Accuracy
# -------------------------
assi[1].plot(
    epoche,
    history.history["accuracy"],
    marker="o",
    label="Training Accuracy"
)
assi[1].plot(
    epoche,
    history.history["val_accuracy"],
    marker="o",
    label="Validation Accuracy"
)
assi[1].axvline(
    migliore_epoca,
    linestyle="--",
    label="Epoca migliore"
)
assi[1].set_title("Andamento dell'Accuracy")
assi[1].set_xlabel("Epoca")
assi[1].set_ylabel("Accuracy")
assi[1].set_xticks(list(epoche))
assi[1].legend()
assi[1].grid(True)

fig.suptitle("Addestramento CNN - Flowers")
fig.tight_layout()

# Salviamo la figura in PNG ad alta risoluzione.
# bbox_inches="tight" evita che titoli o etichette vengano tagliati.
percorso_grafico_training = cartella_grafici / "01_addestramento_cnn_flowers.png"
fig.savefig(
    percorso_grafico_training,
    dpi=300,
    bbox_inches="tight"
)
print("\nGrafico addestramento salvato in:", percorso_grafico_training)

# Mostriamo la figura e poi la chiudiamo per liberare memoria.
plt.show()
plt.close(fig)


# ============================================================
# 29. VALUTAZIONE VALIDATION DOPO EARLY STOPPING
# ============================================================

# EarlyStopping ha ripristinato i pesi dell'epoch migliore.
# Valutiamo di nuovo il modello con quei pesi ripristinati.
print("\n" + "=" * 60)
print("VALIDAZIONE DOPO IL RIPRISTINO DEI PESI")
print("=" * 60)

val_loss_best, val_accuracy_best = modello_cnn.evaluate(
    validation_ds,
    verbose=1
)

print("\nValidation Loss:", val_loss_best)
print("Validation Accuracy:", val_accuracy_best)
print("Validation Accuracy percentuale:", val_accuracy_best * 100)


# ============================================================
# 30. VALUTAZIONE FINALE TEST SET
# ============================================================

# Il test set non viene usato per aggiornare i pesi né per decidere
# quando fermare l'addestramento. Lo utilizziamo per la valutazione finale.
print("\n" + "=" * 60)
print("VALUTAZIONE FINALE TEST SET")
print("=" * 60)

test_loss, test_accuracy = modello_cnn.evaluate(
    test_ds,
    verbose=1
)

print("\nTest Loss:", test_loss)
print("Test Accuracy:", test_accuracy)
print("Test Accuracy percentuale:", test_accuracy * 100)


# ============================================================
# 31. PREDIZIONI SUL TEST SET
# ============================================================

print("\n" + "=" * 60)
print("CALCOLO PREDIZIONI TEST SET")
print("=" * 60)

# In queste liste raccogliamo, per ogni immagine del test,
# la categoria reale e quella scelta dalla rete.
etichette_reali = []
etichette_predette = []

for immagini_batch, etichette_batch in test_ds:
    # predict restituisce una riga di probabilità per ogni immagine.
    probabilita_batch = modello_cnn.predict(immagini_batch, verbose=0)

    # Le etichette originali sono One-Hot.
    # argmax trasforma ogni riga nell'indice della classe reale.
    classi_reali_batch = np.argmax(etichette_batch.numpy(), axis=1)

    # Dalle probabilità scegliamo la classe con il valore più alto.
    classi_predette_batch = np.argmax(probabilita_batch, axis=1)

    # Aggiungiamo i risultati delle immagini del batch alle liste.
    etichette_reali.extend(classi_reali_batch.tolist())
    etichette_predette.extend(classi_predette_batch.tolist())

# Convertiamo le liste in array NumPy per calcolare la matrice.
etichette_reali = np.array(etichette_reali)
etichette_predette = np.array(etichette_predette)

print("\nNumero immagini analizzate:", len(etichette_reali))


# ============================================================
# 32. CONFUSION MATRIX
# ============================================================

print("\n" + "=" * 60)
print("CONFUSION MATRIX - TEST SET")
print("=" * 60)

# Righe = classi reali.
# Colonne = classi previste dalla rete.
# La diagonale principale contiene le classificazioni corrette.
matrice_confusione = tf.math.confusion_matrix(
    etichette_reali,
    etichette_predette,
    num_classes=numero_classi
).numpy()

print("\nOrdine delle classi:")
print(class_names)
print("\nMatrice di confusione:")
print(matrice_confusione)


# ============================================================
# 33. NORMALIZZAZIONE CONFUSION MATRIX
# ============================================================

# La somma di ogni riga indica quante immagini reali appartengono
# a quella categoria.
totale_per_classe = matrice_confusione.sum(axis=1)

# Dividiamo ogni cella per il totale della sua riga e moltiplichiamo
# per 100: otteniamo le percentuali di classificazione per classe.
# where evita divisioni per zero nel caso in cui una classe non abbia
# immagini nel test set.
matrice_percentuale = np.divide(
    matrice_confusione,
    totale_per_classe[:, np.newaxis],
    out=np.zeros_like(matrice_confusione, dtype=float),
    where=totale_per_classe[:, np.newaxis] != 0
) * 100

print("\n" + "=" * 60)
print("CONFUSION MATRIX NORMALIZZATA - PERCENTUALI")
print("=" * 60)
print("\nLe righe rappresentano le classi reali.")
print("Le colonne rappresentano le classi previste.")
print("\nPercentuali:")
print(np.round(matrice_percentuale, 2))


# ============================================================
# 34. ACCURATEZZA PER SINGOLA CLASSE
# ============================================================

# La diagonale della matrice normalizzata indica la percentuale
# di immagini di ogni classe riconosciute correttamente.
print("\n" + "=" * 60)
print("RISULTATI PER SINGOLA CATEGORIA")
print("=" * 60)

for indice, classe in enumerate(class_names):
    immagini_classe = totale_per_classe[indice]
    corrette = matrice_confusione[indice, indice]
    percentuale_corretta = matrice_percentuale[indice, indice]

    print(f"\nCategoria: {classe}")
    print("Immagini reali:", immagini_classe)
    print("Immagini riconosciute correttamente:", corrette)
    print("Percentuale riconosciuta correttamente:", round(percentuale_corretta, 2), "%")


# ============================================================
# 35. GRAFICI CONFUSION MATRIX + SALVATAGGIO PNG
# ============================================================

# ------------------------------------------------------------
# 35A. CONFUSION MATRIX CON CONTEGGI ASSOLUTI
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 7))

# imshow trasforma la matrice numerica in una rappresentazione a colori.
immagine_plot = ax.imshow(matrice_confusione, cmap="Blues")

# La barra laterale spiega a quale numero corrispondono i colori.
fig.colorbar(immagine_plot, ax=ax, label="Numero di immagini")

# Impostiamo i nomi delle classi sui due assi.
ax.set_xticks(range(numero_classi))
ax.set_yticks(range(numero_classi))
ax.set_xticklabels(class_names, rotation=45, ha="right")
ax.set_yticklabels(class_names)
ax.set_xlabel("Categoria prevista")
ax.set_ylabel("Categoria reale")
ax.set_title("Confusion Matrix - Flowers Test Set")

# Scriviamo il numero dentro ogni cella.
# Usiamo il bianco nelle celle scure e il nero in quelle chiare.
soglia_colore = matrice_confusione.max() / 2

for r in range(numero_classi):
    for c in range(numero_classi):
        valore = matrice_confusione[r, c]
        colore_testo = "white" if valore > soglia_colore else "black"

        ax.text(
            c,
            r,
            str(valore),
            ha="center",
            va="center",
            color=colore_testo
        )

fig.tight_layout()
percorso_grafico_confusione = cartella_grafici / "02_confusion_matrix_conteggi.png"
fig.savefig(
    percorso_grafico_confusione,
    dpi=300,
    bbox_inches="tight"
)
print("\nConfusion Matrix (conteggi) salvata in:", percorso_grafico_confusione)
plt.show()
plt.close(fig)


# ------------------------------------------------------------
# 35B. CONFUSION MATRIX NORMALIZZATA IN PERCENTUALE
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 7))

# vmin=0 e vmax=100 mantengono la scala dei colori da 0% a 100%.
immagine_plot = ax.imshow(
    matrice_percentuale,
    cmap="Blues",
    vmin=0,
    vmax=100
)

fig.colorbar(immagine_plot, ax=ax, label="Percentuale (%)")

ax.set_xticks(range(numero_classi))
ax.set_yticks(range(numero_classi))
ax.set_xticklabels(class_names, rotation=45, ha="right")
ax.set_yticklabels(class_names)
ax.set_xlabel("Categoria prevista")
ax.set_ylabel("Categoria reale")
ax.set_title("Confusion Matrix normalizzata - Flowers Test Set")

# Scriviamo la percentuale in ogni cella.
for r in range(numero_classi):
    for c in range(numero_classi):
        valore = matrice_percentuale[r, c]
        colore_testo = "white" if valore > 50 else "black"

        ax.text(
            c,
            r,
            f"{valore:.1f}%",
            ha="center",
            va="center",
            color=colore_testo
        )

fig.tight_layout()
percorso_grafico_confusione_percentuale = (
    cartella_grafici / "03_confusion_matrix_percentuali.png"
)
fig.savefig(
    percorso_grafico_confusione_percentuale,
    dpi=300,
    bbox_inches="tight"
)
print(
    "Confusion Matrix (percentuali) salvata in:",
    percorso_grafico_confusione_percentuale
)
plt.show()
plt.close(fig)


# ============================================================
# 36. PREVISIONE SU UNA SINGOLA IMMAGINE ESTERNA
# ============================================================

print("\n" + "=" * 60)
print("PREVISIONE SU UNA FOTOGRAFIA ESTERNA")
print("=" * 60)


# ------------------------------------------------------------
# 36A. INDIVIDUAZIONE DELLA FOTOGRAFIA
# ------------------------------------------------------------

# La fotografia fiore_prova.jpg deve trovarsi nella stessa cartella
# dello script Python, non dentro le cartelle del dataset.
percorso_immagine = cartella_progetto / "fiore_prova.jpg"

# Verifichiamo che il file esista nel percorso previsto.
if not percorso_immagine.is_file():
    raise FileNotFoundError(
        f"Fotografia non trovata: {percorso_immagine}\n"
        "Inserisci fiore_prova.jpg nella cartella dello script Python."
    )

print("\nFotografia individuata:")
print(percorso_immagine)


# ------------------------------------------------------------
# 36B. CARICAMENTO DELLA FOTOGRAFIA
# ------------------------------------------------------------

# Conserviamo una versione originale per mostrarla nel grafico.
# In questo modo la fotografia visualizzata non risulterà sgranata.
immagine_da_mostrare = tf.keras.utils.load_img(
    percorso_immagine,
    color_mode="rgb"
)

# Per la rete, invece, ridimensioniamo la fotografia a 64x64 pixel,
# perché il modello è stato addestrato con immagini di queste dimensioni.
immagine_per_modello = tf.keras.utils.load_img(
    percorso_immagine,
    target_size=dimensione_immagine,
    color_mode="rgb"
)

print("\nImmagine caricata correttamente.")


# ------------------------------------------------------------
# 36C. CONVERSIONE IN ARRAY NUMPY
# ------------------------------------------------------------

# La rete non riceve direttamente un file JPG.
# Deve ricevere i valori numerici dei pixel.
immagine_array = tf.keras.utils.img_to_array(immagine_per_modello)

print("\nDimensioni dell'immagine prima del batch:")
print(immagine_array.shape)


# ------------------------------------------------------------
# 36D. AGGIUNTA DELLA DIMENSIONE BATCH
# ------------------------------------------------------------

# L'immagine singola ha forma (64, 64, 3).
# Keras si aspetta però quattro dimensioni:
# (numero immagini, altezza, larghezza, canali).
# expand_dims aggiunge la dimensione iniziale: (1, 64, 64, 3).
immagine_array = np.expand_dims(immagine_array, axis=0)

print("\nDimensioni dopo l'aggiunta del batch:")
print(immagine_array.shape)


# ------------------------------------------------------------
# 36E. PREVISIONE DELLA CNN
# ------------------------------------------------------------

# Passiamo la fotografia al modello già addestrato.
# Il modello restituisce cinque probabilità, una per ogni fiore.
# [0] seleziona la prima (e unica) riga, perché abbiamo una sola immagine.
probabilita = modello_cnn.predict(immagine_array, verbose=0)[0]


# ------------------------------------------------------------
# 36F. INDIVIDUAZIONE DELLA CLASSE PREVISTA
# ------------------------------------------------------------

# argmax restituisce l'indice del valore più alto tra le probabilità.
indice_predetto = np.argmax(probabilita)

# Usiamo quell'indice per risalire al nome della categoria.
classe_predetta = class_names[indice_predetto]

# Trasformiamo la probabilità più alta in percentuale.
percentuale = probabilita[indice_predetto] * 100

print("\n" + "=" * 60)
print("RISULTATO DELLA PREVISIONE")
print("=" * 60)
print("\nFiore riconosciuto:", classe_predetta)
print("Probabilità stimata:", round(percentuale, 2), "%")


# ------------------------------------------------------------
# 36G. VISUALIZZAZIONE DI TUTTE LE PROBABILITÀ
# ------------------------------------------------------------

# Stampiamo le probabilità di tutte le classi, non soltanto quella maggiore.
# zip associa ogni nome di classe alla probabilità corrispondente.
print("\nProbabilità per ogni categoria:")

for classe, probabilita_classe in zip(class_names, probabilita):
    print(
        classe,
        "->",
        round(probabilita_classe * 100, 2),
        "%"
    )


# ------------------------------------------------------------
# 36H. VISUALIZZAZIONE E SALVATAGGIO DELLA PREVISIONE
# ------------------------------------------------------------

# Mostriamo la fotografia originale insieme alla previsione.
fig, ax = plt.subplots(figsize=(7, 7))
ax.imshow(immagine_da_mostrare)
ax.set_title(
    f"Previsione: {classe_predetta} ({percentuale:.2f}%)"
)
ax.axis("off")
fig.tight_layout()

# Salviamo anche la fotografia con il risultato della previsione.
percorso_previsione = cartella_grafici / "04_predizione_fiore.png"
fig.savefig(
    percorso_previsione,
    dpi=300,
    bbox_inches="tight"
)

print("\nImmagine della previsione salvata in:")
print(percorso_previsione)

plt.show()
plt.close(fig)


# ============================================================
# 37. SALVATAGGIO DEL MODELLO CNN E DEI NOMI DELLE CLASSI
# ============================================================

print("\n" + "=" * 60)
print("SALVATAGGIO MODELLO CNN")
print("=" * 60)


# ------------------------------------------------------------
# 37A. DEFINIZIONE DEL PERCORSO DEL MODELLO
# ------------------------------------------------------------

# Salviamo il modello nella cartella del progetto.
# L'estensione .keras è il formato nativo di salvataggio Keras.
percorso_modello = cartella_progetto / "cnn_flowers.keras"


# ------------------------------------------------------------
# 37B. SALVATAGGIO DEL MODELLO
# ------------------------------------------------------------

# Salviamo l'intera rete neurale:
# - architettura dei livelli;
# - pesi e bias appresi durante l'addestramento;
# - configurazione necessaria per ricaricare il modello.
modello_cnn.save(percorso_modello)

print("\nModello salvato correttamente:")
print(percorso_modello)


# ------------------------------------------------------------
# 37C. SALVATAGGIO DEI NOMI DELLE CLASSI
# ------------------------------------------------------------

# Il modello restituisce probabilità numeriche.
# Dobbiamo conservare anche l'ordine delle categorie per sapere
# a quale fiore corrisponde ciascun indice.
percorso_classi = cartella_progetto / "classi_flowers.txt"

# Scriviamo un nome per riga, mantenendo l'ordine usato dal modello.
percorso_classi.write_text(
    "\n".join(class_names),
    encoding="utf-8"
)

print("\nNomi delle categorie salvati:")
print(percorso_classi)


# ------------------------------------------------------------
# 37D. CONFERMA DEL SALVATAGGIO
# ------------------------------------------------------------

# stat().st_size restituisce la dimensione del file in byte.
# Dividiamo per 1024 due volte per ottenere i Megabyte.
dimensione_modello_mb = percorso_modello.stat().st_size / (1024 * 1024)

print("\nDimensione del modello:")
print(round(dimensione_modello_mb, 2), "MB")
print("\nSalvataggio completato!")


# ============================================================
# 38. RIEPILOGO FINALE ESERCIZIO
# ============================================================

print("\n" + "=" * 60)
print("RIEPILOGO FINALE - CNN FLOWERS")
print("=" * 60)

print("\nNumero totale immagini:", numero_immagini_dataset)
print("Numero categorie:", numero_classi)
print("Epoca migliore:", migliore_epoca)
print("Validation Accuracy:", round(val_accuracy_best * 100, 2), "%")
print("Test Accuracy:", round(test_accuracy * 100, 2), "%")
print("Test Loss:", round(test_loss, 4))
print("Immagini test analizzate:", len(etichette_reali))
print("Classificazioni corrette:", int(np.trace(matrice_confusione)))
print(
    "Classificazioni errate:",
    int(len(etichette_reali) - np.trace(matrice_confusione))
)

print("\nEsercitazione CNN completata.")
print("\nGrafici PNG salvati nella cartella:", cartella_grafici)
print("Modello salvato in:", percorso_modello)
print("Classi salvate in:", percorso_classi)


# ============================================================
# FINE PROGRAMMA
# ============================================================

print("\n" + "=" * 60)
print("FINE PROGRAMMA")
print("=" * 60)
