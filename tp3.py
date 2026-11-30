import math
import re
from collections import Counter, defaultdict

# ============================================================
# EXERCICE 1 : CONSTITUTION DU CORPUS
# ============================================================

def charger_documents(fichier):
    documents = {}

    with open(fichier, "r", encoding="utf-8") as f:
        for ligne in f:
            doc_id, texte = ligne.strip().split("\t", 1)
            documents[doc_id] = texte

    return documents


documents = charger_documents("documents.tsv")

N = len(documents)

print("Nombre de documents :", N)

# ============================================================
# EXERCICE 2 : PRETRAITEMENT
# ============================================================

STOPWORDS = {
    "the", "a", "an", "is", "are", "and", "or", "not",
    "of", "to", "in", "for", "on", "using", "use", "as",
    "by", "with", "from", "this", "that", "over", "into",
    "between", "their", "its", "was", "were", "be", "been",
    "it", "all", "can", "at", "which", "according"
}


def preprocess(text, normalization=False):
    # 1. Passage en minuscules
    text = text.lower()

    # 2. Tokenisation
    tokens = re.findall(r"\b[a-z]+\b", text)

    # 3. Suppression des stopwords
    tokens = [token for token in tokens if token not in STOPWORDS]

    # 4. Normalisation morphologique simplifiée (pour expérience)
    if normalization:
        tokens = [
            "model" if token == "models" else token
            for token in tokens
        ]

    return tokens


# Affichage demandé pour trois documents
for doc_id in ["D1", "D2", "D3"]:
    text = documents[doc_id]

    print("\nDocument :", doc_id)
    print("Texte original :", text)

    tokens = re.findall(r"\b[a-zA-Z]+\b", text.lower())
    print("Tokens :", tokens)

    filtered = [token for token in tokens if token not in STOPWORDS]
    print("Après suppression des stopwords :", filtered)

    print("Termes finalement indexés :", preprocess(text))


# ============================================================
# EXERCICE 3 : INDEX INVERSE ENRICHI
# ============================================================

def construire_index_enrichi(documents, normalization=False):
    index_inverse = defaultdict(lambda: {
        "df": 0,
        "postings": {}
    })

    for doc_id, text in documents.items():

        # Prétraitement du document
        tokens = preprocess(text, normalization)

        # TF de chaque terme dans le document
        compteur = Counter(tokens)

        for terme, tf in compteur.items():

            # Ajouter le document dans les postings
            index_inverse[terme]["postings"][doc_id] = {
                "tf": tf
            }

    # Calcul du DF pour chaque terme
    for terme in index_inverse:
        index_inverse[terme]["df"] = len(
            index_inverse[terme]["postings"]
        )

    return dict(index_inverse)


index_inverse = construire_index_enrichi(documents)

print("\n========== INDEX INVERSE ENRICHI ==========")

for terme in sorted(index_inverse):
    df = index_inverse[terme]["df"]

    postings = []

    for doc_id, info in index_inverse[terme]["postings"].items():
        postings.append(f"{doc_id}(tf={info['tf']})")

    print(f"{terme:15} DF={df:2} | {', '.join(postings)}")


# ============================================================
# EXERCICE 4 : CALCUL DE IDF
# ============================================================

def calculer_idf(terme, index_inverse, N):

    if terme not in index_inverse:
        return 0

    df = index_inverse[terme]["df"]

    return math.log10(N / df)


print("\n========== TABLEAU DF / IDF ==========")

for terme in ["information", "retrieval", "vector", "boolean"]:
    if terme in index_inverse:
        df = index_inverse[terme]["df"]
        idf = calculer_idf(terme, index_inverse, N)

        print(f"{terme:15} DF={df:2} IDF={idf:.4f}")


# Termes DF maximal et minimal
terme_df_max = max(
    index_inverse,
    key=lambda terme: index_inverse[terme]["df"]
)

terme_df_min = min(
    index_inverse,
    key=lambda terme: index_inverse[terme]["df"]
)

# Terme ayant le plus grand IDF
terme_idf_max = max(
    index_inverse,
    key=lambda terme: calculer_idf(terme, index_inverse, N)
)

print("\nTerme DF maximal :", terme_df_max)
print("DF =", index_inverse[terme_df_max]["df"])

print("\nTerme DF minimal :", terme_df_min)
print("DF =", index_inverse[terme_df_min]["df"])

print("\nTerme IDF maximal :", terme_idf_max)
print("IDF =", calculer_idf(terme_idf_max, index_inverse, N))


# ============================================================
# EXERCICE 5 : CALCUL TF-IDF
# ============================================================

def poids_tfidf(terme, doc_id, index_inverse, N):

    # Si le terme n'existe pas dans l'index
    if terme not in index_inverse:
        return 0

    postings = index_inverse[terme]["postings"]

    # Si le document ne contient pas le terme
    if doc_id not in postings:
        return 0

    tf = postings[doc_id]["tf"]
    idf = calculer_idf(terme, index_inverse, N)

    # Formule TF-IDF du TP
    poids = (1 + math.log10(tf)) * idf

    return poids


# Affichage des poids TF-IDF du document D8
doc_id = "D8"

print(f"\n========== TF-IDF DE {doc_id} ==========")

termes_document = []

for terme in index_inverse:
    if doc_id in index_inverse[terme]["postings"]:

        tf = index_inverse[terme]["postings"][doc_id]["tf"]
        df = index_inverse[terme]["df"]
        idf = calculer_idf(terme, index_inverse, N)
        poids = poids_tfidf(terme, doc_id, index_inverse, N)

        termes_document.append(
            (terme, tf, df, idf, poids)
        )

# Trier par TF-IDF décroissant
termes_document.sort(
    key=lambda x: x[4],
    reverse=True
)

print(f"{'TERM':15} {'TF':5} {'DF':5} {'IDF':10} {'TF-IDF':10}")

for terme, tf, df, idf, poids in termes_document:
    print(f"{terme:15} {tf:<5} {df:<5} {idf:<10.4f} {poids:<10.4f}")


# ============================================================
# EXERCICE 6 : VECTEURS DOCUMENTS
# ============================================================

vocabulary = sorted(index_inverse.keys())


def document_vector(doc_id, vocabulary, index_inverse, N):

    vector = []

    for terme in vocabulary:
        poids = poids_tfidf(
            terme,
            doc_id,
            index_inverse,
            N
        )

        vector.append(poids)

    return vector


print("\n========== VECTEURS DOCUMENTS ==========")

for doc_id in ["D1", "D2", "D3"]:

    vector = document_vector(
        doc_id,
        vocabulary,
        index_inverse,
        N
    )

    zeros = vector.count(0)

    print("\nDocument :", doc_id)
    print("Vecteur :", vector)
    print("Nombre de composantes nulles :", zeros)


# ============================================================
# EXERCICE 7 : VECTEUR REQUETE
# ============================================================

def query_vector(query, vocabulary, index_inverse, N):

    tokens = preprocess(query)

    # TF des termes dans la requête
    compteur = Counter(tokens)

    vector_q = []

    for terme in vocabulary:

        tf_query = compteur.get(terme, 0)

        if tf_query > 0:
            idf = calculer_idf(terme, index_inverse, N)

            poids = (1 + math.log10(tf_query)) * idf

        else:
            poids = 0

        vector_q.append(poids)

    return vector_q


q = "information retrieval model"

vector_q = query_vector(
    q,
    vocabulary,
    index_inverse,
    N
)

print("\n========== VECTEUR REQUETE ==========")
print("Query :", q)

for terme, poids in zip(vocabulary, vector_q):
    if poids != 0:
        print(terme, ":", round(poids, 4))


# ============================================================
# EXERCICE 8 : SIMILARITE COSINUS
# ============================================================

def cosine_similarity(v1, v2):

    # 1. Produit scalaire
    produit_scalaire = sum(
        a * b for a, b in zip(v1, v2)
    )

    # 2. Norme du vecteur 1
    norme_v1 = math.sqrt(
        sum(a * a for a in v1)
    )

    # 3. Norme du vecteur 2
    norme_v2 = math.sqrt(
        sum(b * b for b in v2)
    )

    # 4. Gestion des vecteurs nuls
    if norme_v1 == 0 or norme_v2 == 0:
        return 0

    # 5. Calcul du cosinus
    score = produit_scalaire / (norme_v1 * norme_v2)

    return score


print("\n========== SIMILARITE COSINUS ==========")

for doc_id in documents:

    vector_d = document_vector(
        doc_id,
        vocabulary,
        index_inverse,
        N
    )

    score = cosine_similarity(vector_q, vector_d)

    print(doc_id, ":", round(score, 4))


# ============================================================
# EXERCICE 9 : SEARCH ET TOP-K
# ============================================================

def search(query, documents, index_inverse, vocabulary, N, k=5):

    # Construire le vecteur de la requête
    vector_q = query_vector(
        query,
        vocabulary,
        index_inverse,
        N
    )

    results = []

    # Calculer le score de chaque document
    for doc_id, text in documents.items():

        vector_d = document_vector(
            doc_id,
            vocabulary,
            index_inverse,
            N
        )

        score = cosine_similarity(vector_q, vector_d)

        # Éliminer les scores nuls
        if score > 0:
            results.append((doc_id, score, text))

    # Trier par score décroissant
    results.sort(
        key=lambda x: x[1],
        reverse=True
    )

    # Retourner les k premiers
    return results[:k]


# Cinq requêtes de test
queries = [
    "information retrieval model",
    "vector documents queries",
    "boolean search operators",
    "TF IDF ranking",
    "dense retrieval embeddings"
]


print("\n========== TEST DES 5 REQUETES ==========")

for query in queries:

    results = search(
        query,
        documents,
        index_inverse,
        vocabulary,
        N,
        k=5
    )

    print("\nQuery >", query)
    print("\nTOP-5 RESULTS")

    for rank, (doc_id, score, text) in enumerate(results, start=1):

        print(
            rank,
            doc_id,
            round(score, 4),
            "|",
            text
        )


# ============================================================
# EXERCICE 10 : MODEL VS MODELS
# ============================================================

# Documents utilisés dans l'expérience
doc_model = "D2"
doc_models = "D20"

query_experiment = "information retrieval model"


# -------------------- EXPERIENCE A --------------------
# Sans normalisation morphologique

index_A = construire_index_enrichi(
    documents,
    normalization=False
)

vocabulary_A = sorted(index_A.keys())

results_A = search(
    query_experiment,
    documents,
    index_A,
    vocabulary_A,
    N,
    k=N
)


# -------------------- EXPERIENCE B --------------------
# Avec normalisation morphologique simplifiée

index_B = construire_index_enrichi(
    documents,
    normalization=True
)

vocabulary_B = sorted(index_B.keys())

results_B = search(
    query_experiment,
    documents,
    index_B,
    vocabulary_B,
    N,
    k=N
)


def trouver_score(results, doc_id):

    for rank, (id_doc, score, text) in enumerate(results, start=1):

        if id_doc == doc_id:
            return score, rank

    return 0, None


score_model_A, rang_model_A = trouver_score(
    results_A,
    doc_model
)

score_models_A, rang_models_A = trouver_score(
    results_A,
    doc_models
)

score_model_B, rang_model_B = trouver_score(
    results_B,
    doc_model
)

score_models_B, rang_models_B = trouver_score(
    results_B,
    doc_models
)


print("\n========== EXPERIENCE MODEL / MODELS ==========")

print(
    f"{'Document':20} "
    f"{'Score sans norm.':20} "
    f"{'Score avec norm.':20} "
    f"{'Rang sans norm.':20} "
    f"{'Rang avec norm.':20}"
)

print(
    f"{doc_model + ' (model)':20} "
    f"{score_model_A:<20.4f} "
    f"{score_model_B:<20.4f} "
    f"{str(rang_model_A):20} "
    f"{str(rang_model_B):20}"
)

print(
    f"{doc_models + ' (models)':20} "
    f"{score_models_A:<20.4f} "
    f"{score_models_B:<20.4f} "
    f"{str(rang_models_A):20} "
    f"{str(rang_models_B):20}"
)


# ============================================================
# EXERCICE 11 : RECHERCHE BOOLEENNE AND
# ============================================================

def recherche_booleenne_AND(query, documents, index_inverse):

    tokens = preprocess(query)

    # Si la requête est vide
    if not tokens:
        return []

    # Liste des documents pour chaque terme
    listes_documents = []

    for terme in tokens:

        if terme in index_inverse:

            doc_ids = set(
                index_inverse[terme]["postings"].keys()
            )

            listes_documents.append(doc_ids)

        else:
            # Un terme absent entraîne une intersection vide
            return []

    # Intersection des postings lists
    resultat = listes_documents[0]

    for liste in listes_documents[1:]:
        resultat = resultat.intersection(liste)

    return sorted(resultat)


query_boolean = "information retrieval model"

print("\n========== COMPARAISON AND / TF-IDF ==========")

print("\nRequête :", query_boolean)

# Mode A : Booléen AND
resultats_AND = recherche_booleenne_AND(
    query_boolean,
    documents,
    index_inverse
)

print("\nRésultats Booléen AND :")
print(resultats_AND)


# Mode B : Vectoriel TF-IDF
resultats_vectoriels = search(
    query_boolean,
    documents,
    index_inverse,
    vocabulary,
    N,
    k=5
)

print("\nRésultats Vectoriel TF-IDF :")

for rank, (doc_id, score, text) in enumerate(
    resultats_vectoriels,
    start=1
):

    print(
        rank,
        doc_id,
        round(score, 4),
        "|",
        text
    )


# ============================================================
# EXERCICE 12 : FIGL SEARCH ENGINE V2
# ============================================================

print("\n")
print("=" * 50)
print("        FIGL SEARCH ENGINE V2")
print("=" * 50)

print("Documents indexed :", N)
print("Vocabulary size   :", len(vocabulary))

print("\nChoisir le nombre de résultats :")
print("1 - Top-3")
print("2 - Top-5")
print("3 - Top-10")

choix = input("Votre choix : ")

if choix == "1":
    k = 3

elif choix == "2":
    k = 5

elif choix == "3":
    k = 10

else:
    k = 5


# Boucle interactive : plusieurs requêtes
while True:

    query = input("\nQuery > ")

    # Quitter le moteur
    if query.lower() in ["exit", "quit", "stop"]:
        print("Fin du moteur de recherche.")
        break

    results = search(
        query,
        documents,
        index_inverse,
        vocabulary,
        N,
        k=k
    )

    if not results:
        print("Aucun document pertinent trouvé.")

    else:

        print("\nRESULTS")

        for rank, (doc_id, score, text) in enumerate(
            results,
            start=1
        ):

            print(f"\n{rank}. {doc_id} | Score = {score:.4f}")
            print(text)