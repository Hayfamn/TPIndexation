
import csv
import re
import math
import matplotlib.pyplot as plt
print("Matplotlib installé correctement")


def preprocess(texte):
    """Met le texte en minuscules et extrait les mots."""
    return re.findall(r"\b\w+\b", texte.lower())



def charger_documents(nom_fichier):
    """Charge les documents depuis un fichier TSV."""
    documents = {}

    with open(nom_fichier, "r", encoding="utf-8-sig", newline="") as fichier:
        lecteur = csv.reader(fichier, delimiter="\t")

        for ligne in lecteur:
            if len(ligne) < 2:
                continue

            if ligne[0].strip().lower() in ("doc_id", "docid"):
                continue

            doc_id = ligne[0].strip()
            texte = ligne[1].strip()

            documents[doc_id] = texte

    return documents


def charger_requetes(fichier):
    requetes = {}

    with open(fichier, "r", encoding="utf-8-sig") as f:
        lecteur = csv.reader(f, delimiter="\t")

        next(lecteur, None)  # Ignorer l'en-tête

        for ligne in lecteur:
            if len(ligne) < 2:
                continue

            query_id = ligne[0].strip()
            texte = ligne[1].strip()

            requetes[query_id] = texte

    return requetes

def charger_qrels(fichier):
    qrels = {}

    with open(fichier, "r", encoding="utf-8-sig") as f:
        lecteur = csv.reader(f, delimiter="\t")

        for ligne in lecteur:
            if len(ligne) < 3:
                continue
            if ligne[0].strip().lower() == "queryid":
                continue

            query_id = ligne[0].strip()
            doc_id = ligne[1].strip()
            grade = int(ligne[2].strip())

            if query_id not in qrels:
                qrels[query_id] = {}

            qrels[query_id][doc_id] = grade

    return qrels

def precision_at_k(ranking, qrels_q, k):
    top_k = ranking[:k]

    pertinents = sum(
        1 for doc_id in top_k
        if qrels_q.get(doc_id, 0) >= 1
    )

    return pertinents / k if k > 0 else 0


def recall_at_k(ranking, qrels_q, k):
    total_pertinents = sum(
        1 for grade in qrels_q.values()
        if grade >= 1
    )

    if total_pertinents == 0:
        return 0

    pertinents_top_k = sum(
        1 for doc_id in ranking[:k]
        if qrels_q.get(doc_id, 0) >= 1
    )

    return pertinents_top_k / total_pertinents


def average_precision(ranking, qrels_q):
    total_pertinents = sum(
        1 for grade in qrels_q.values()
        if grade >= 1
    )

    if total_pertinents == 0:
        return 0

    somme_precision = 0
    nombre_pertinents_trouves = 0

    for rang, doc_id in enumerate(ranking, start=1):
        if qrels_q.get(doc_id, 0) >= 1:
            nombre_pertinents_trouves += 1

            precision = nombre_pertinents_trouves / rang
            somme_precision += precision

    return somme_precision / total_pertinents


def mean_average_precision(classements, qrels):
    """
    classements : dict QueryID -> liste de DocID
    qrels : dict QueryID -> dict DocID/Grade
    """
    scores_ap = []

    for query_id, ranking in classements.items():
        jugements = qrels.get(query_id, {})

        scores_ap.append(
            average_precision(ranking, jugements)
        )

    if len(scores_ap) == 0:
        return 0

    return sum(scores_ap) / len(scores_ap)

def recherche_tfidf(query, documents, index_inverse, N):
    scores = {}
    poids_query = {}

    termes_query = list(dict.fromkeys(preprocess(query)))

    for terme in termes_query:
        if terme in index_inverse:
            df_t = index_inverse[terme]["df"]
            idf = idf_tfidf(N, df_t)
            poids_query[terme] = idf

    norme_query = math.sqrt(
        sum(poids ** 2 for poids in poids_query.values())
    )

    for doc_id, texte in documents.items():
        tokens = preprocess(texte)
        poids_doc = {}

        for terme in set(tokens):
            if terme in index_inverse:
                df_t = index_inverse[terme]["df"]
                idf = idf_tfidf(N, df_t)
                tf = tokens.count(terme)

                poids_doc[terme] = tf * idf

        produit = sum(
            poids_query.get(terme, 0) * poids_doc.get(terme, 0)
            for terme in termes_query
        )

        norme_doc = math.sqrt(
            sum(poids ** 2 for poids in poids_doc.values())
        )

        if norme_query != 0 and norme_doc != 0:
            scores[doc_id] = produit / (norme_query * norme_doc)

    classement = sorted(
        scores.items(),
        key=lambda x: (-x[1], x[0])
    )

    return [doc_id for doc_id, score in classement]

def recherche_boolean_and(query, index_inverse, documents):
    termes = list(dict.fromkeys(preprocess(query)))

    if not termes:
        return []

    listes_docs = []

    for terme in termes:
        if terme not in index_inverse:
            return []

        docs_terme = set(
            index_inverse[terme]["postings"].keys()
        )

        listes_docs.append(docs_terme)

    resultat = listes_docs[0]

    for liste_docs in listes_docs[1:]:
        resultat = resultat.intersection(liste_docs)

    # Le TP demande l'ordre des DocID pour le modèle Booléen AND
    return sorted(resultat)

def evaluer_modeles(documents, index_inverse,
                    doc_len, avgdl, N,
                    requetes, qrels):

    print("\n========== EVALUATION EXERCICE 9 ==========")

    modeles = {
        "Booléen AND": {},
        "TF-IDF + cosinus": {},
        "BM25": {}
    }

    for query_id, query in requetes.items():

        jugements = qrels.get(query_id, {})

        # Booléen AND
        ranking_and = recherche_boolean_and(
            query, index_inverse, documents
        )

        modeles["Booléen AND"][query_id] = ranking_and

        # TF-IDF
        ranking_tfidf = recherche_tfidf(
            query, documents, index_inverse, N
        )

        modeles["TF-IDF + cosinus"][query_id] = ranking_tfidf

        # BM25
        resultats_bm25, _ = bm25_search(
            query,
            index_inverse,
            documents,
            doc_len,
            avgdl,
            N,
            k1=1.2,
            b=0.75,
            k=N
        )

        ranking_bm25 = [
            resultat["DocID"]
            for resultat in resultats_bm25
        ]

        modeles["BM25"][query_id] = ranking_bm25

    # Calcul des métriques pour chaque modèle
    print("\nModèle\t\t\tP@5\tR@5\tMAP\tnDCG@5")

    for nom_modele, classements in modeles.items():

        valeurs_p = []
        valeurs_r = []
        valeurs_ap = []
        valeurs_ndcg = []

        for query_id, ranking in classements.items():

            jugements = qrels.get(query_id, {})

            valeurs_p.append(
                precision_at_k(ranking, jugements, 5)
            )

            valeurs_r.append(
                recall_at_k(ranking, jugements, 5)
            )

            valeurs_ap.append(
                average_precision(ranking, jugements)
            )

            valeurs_ndcg.append(
                ndcg_at_k(ranking, jugements, 5)
            )

        P = sum(valeurs_p) / len(valeurs_p) if valeurs_p else 0
        R = sum(valeurs_r) / len(valeurs_r) if valeurs_r else 0
        MAP = sum(valeurs_ap) / len(valeurs_ap) if valeurs_ap else 0
        NDCG = sum(valeurs_ndcg) / len(valeurs_ndcg) if valeurs_ndcg else 0

        print(
            f"{nom_modele:<22}",
            f"{P:.4f}\t{R:.4f}\t{MAP:.4f}\t{NDCG:.4f}"
        )

    return modeles

def tester_exercice9():
    print("\n========== EXERCICE 9 : TEST METRIQUES ==========")
    ranking = ["D1", "D2", "D3", "D4", "D5"]

    qrels_test = {
        "D1": 2,
        "D3": 1,
        "D4": 2,
        "D6": 1
    }

    p5 = precision_at_k(ranking, qrels_test, 5)
    r5 = recall_at_k(ranking, qrels_test, 5)
    ap = average_precision(ranking, qrels_test)
    ndcg5 = ndcg_at_k(ranking, qrels_test, 5)

    print("P@5 =", round(p5, 4))
    print("R@5 =", round(r5, 4))
    print("AP =", round(ap, 4))
    print("nDCG@5 =", round(ndcg5, 4))

    assert abs(p5 - 0.6000) < 1e-3
    assert abs(r5 - 0.7500) < 1e-3
    assert abs(ap - 0.6042) < 1e-3
    assert abs(ndcg5 - 0.8017) < 1e-3

    print("\nTous les tests de l'exercice 9 sont reussis !")


def ndcg_at_k(ranking, qrels_q, k):
    import math

    dcg = 0

    for rang, doc_id in enumerate(ranking[:k], start=1):
        grade = qrels_q.get(doc_id, 0)

        dcg += grade / math.log2(rang + 1)

    grades_ideaux = sorted(
        qrels_q.values(),
        reverse=True
    )[:k]

    idcg = 0

    for rang, grade in enumerate(grades_ideaux, start=1):
        idcg += grade / math.log2(rang + 1)

    if idcg == 0:
        return 0

    return dcg / idcg

def afficher_qrels(qrels):
    print("\n========== QRELS ==========")

    for query_id, jugements in qrels.items():
        print("\n", query_id)

        for doc_id, grade in jugements.items():
            print(doc_id, ":", grade)
def construire_stats(documents):
    """Calcule la longueur de chaque document et la moyenne."""

    doc_len = {}

    for doc_id, texte in documents.items():
        termes = preprocess(texte)
        doc_len[doc_id] = len(termes)

    N = len(doc_len)

    avgdl = sum(doc_len.values()) / N if N > 0 else 0

    return doc_len, avgdl




def calculer_df(documents):
    """Compte le nombre de documents contenant chaque terme."""

    df = {}

    for texte in documents.values():
        termes = set(preprocess(texte))

        for terme in termes:
            df[terme] = df.get(terme, 0) + 1

    return df



def construire_index_enrichi(documents):
    """Construit un index avec DF et TF par document."""

    index_inverse = {}

    for doc_id, texte in documents.items():

        termes = preprocess(texte)

        for terme in termes:

            if terme not in index_inverse:
                index_inverse[terme] = {
                    "df": 0,
                    "postings": {}
                }

            postings = index_inverse[terme]["postings"]

            if doc_id not in postings:
                postings[doc_id] = {"tf": 0}
                index_inverse[terme]["df"] += 1

            postings[doc_id]["tf"] += 1

    return index_inverse



def bm25_search(query, index_inverse, documents,
                doc_len, avgdl, N,
                k1=1.2, b=0.75, k=5):

    """Classe les documents avec BM25 en parcourant les postings."""

    scores = {}

    termes_requete = list(dict.fromkeys(preprocess(query)))
    documents_visites = set()

    for terme in termes_requete:

        if terme not in index_inverse:
            continue

    
        idf = idf_bm25(N, index_inverse[terme]["df"])

        postings = index_inverse[terme]["postings"]

        for doc_id, info in postings.items():

            tf = info["tf"]

            documents_visites.add(doc_id)

            
            K = k1 * (
                1 - b + b * doc_len[doc_id] / avgdl
            )

            contribution = idf * (
                tf * (k1 + 1)
            ) / (tf + K)

            scores[doc_id] = scores.get(doc_id, 0) + contribution

    classement = sorted(
        scores.items(),
        key=lambda element: (-element[1], element[0])
    )[:k]


    results = []

    for rang, (doc_id, score) in enumerate(classement, start=1):

        results.append({
            "Rank": rang,
            "DocID": doc_id,
            "Score": score,
            "Document": documents[doc_id]
        })

    return results, len(documents_visites)


def tester_exercice4():

    print("\n========== EXERCICE 4 ==========")

    
    mini_documents = {
        "D1": "information retrieval systems",
        "D2": "information retrieval models vector",
        "D3": "boolean retrieval model",
        "D4": "vector space model information"
    }

    N_mini = len(mini_documents)

    mini_doc_len, mini_avgdl = construire_stats(mini_documents)

    mini_index = construire_index_enrichi(mini_documents)

    query = "information retrieval model"

    resultats, nb_visites = bm25_search(
        query,
        mini_index,
        mini_documents,
        mini_doc_len,
        mini_avgdl,
        N_mini,
        k1=1.2,
        b=0.75,
        k=5
    )

    print("N =", N_mini)
    print("avgdl =", mini_avgdl)

    print("\n=== Classement BM25 ===")

    for resultat in resultats:
        print(
            resultat["Rank"],
            resultat["DocID"],
            round(resultat["Score"], 4)
        )
    scores_attendus = {
        "D3": 1.1150,
        "D4": 0.9919,
        "D1": 0.7576,
        "D2": 0.6740
    }

    print("\n=== Tests automatiques ===")

    for resultat in resultats:

        doc_id = resultat["DocID"]
        score = resultat["Score"]

        attendu = scores_attendus[doc_id]

        assert abs(score - attendu) < 1e-3, (
            f"Erreur pour {doc_id}: "
            f"score obtenu={score}, attendu={attendu}"
        )

        print(doc_id, ": TEST REUSSI")

    print("\n=== Detail du calcul pour D3 ===")

    doc_id = "D3"
    K = 1.2 * (
        1 - 0.75 +
        0.75 * mini_doc_len[doc_id] / mini_avgdl
    )

    print("Longueur D3 =", mini_doc_len[doc_id])
    print("avgdl =", mini_avgdl)
    print("K_D3 =", round(K, 4))

    for terme in preprocess(query):

        info = mini_index[terme]
        tf = info["postings"].get(doc_id, {}).get("tf", 0)

        if tf == 0:
            continue

        idf = idf_bm25(N_mini, info["df"])

        contribution = idf * (
            tf * (1.2 + 1)
        ) / (tf + K)

        print(
            terme,
            "TF =", tf,
            "DF =", info["df"],
            "IDF =", round(idf, 4),
            "Contribution =", round(contribution, 4)
        )

    print("\nTous les tests de l'exercice 4 sont reussis !")


def tester_exercice5():

    print("\n========== EXERCICE 5 ==========")

    import matplotlib.pyplot as plt

    documents_test = {
        "D1": "blockchain technologie securite donnees systeme informatique reseau analyse information",
        "D2": "blockchain blockchain blockchain technologie securite donnees systeme informatique reseau analyse",
        "D3": "blockchain blockchain blockchain blockchain blockchain blockchain blockchain blockchain blockchain blockchain"
    }

    N = len(documents_test)
    doc_len, avgdl = construire_stats(documents_test)
    index = construire_index_enrichi(documents_test)

    termes = [1, 2, 3, 5, 10]
    valeurs_k1 = [0.5, 1.2, 2.0, 5.0, 10.0]

    df = index["blockchain"]["df"]
    idf = idf_bm25(N, df)

    print("Nombre de documents :", N)
    print("Longueur moyenne :", avgdl)
    print("DF blockchain :", df)

    plt.figure(figsize=(9, 5))

    for k1 in valeurs_k1:

        scores = []

        for tf in termes:

            K = k1 * (
                1 - 0.75 +
                0.75 * 1  # longueur / longueur moyenne = 1
            )

            score = idf * (
                tf * (k1 + 1)
            ) / (tf + K)

            scores.append(score)

        print("\nk1 =", k1)
        for tf, score in zip(termes, scores):
            print("TF =", tf, "Score BM25 =", round(score, 4))

        plt.plot(termes, scores, marker="o", label=f"k1 = {k1}")

    plt.plot(termes, termes, marker="x", linestyle="--", label="TF brut")

    plt.xlabel("Frequence du terme (TF)")
    plt.ylabel("Score")
    plt.title("Influence de k1 sur la saturation du TF")
    plt.legend()
    plt.grid(True)
    plt.savefig("exercice5_saturation_tf.png")
    plt.show()

    print("\nGraphique enregistre : exercice5_saturation_tf.png")

def tester_exercice6():

    print("\n========== EXERCICE 6 ==========")

    import matplotlib.pyplot as plt

    documents_test = {
        "D1": "blockchain securite",
        "D2": "blockchain securite donnees systeme informatique",
        "D3": "blockchain securite donnees systeme informatique reseau analyse information recherche modele"
    }

    N = len(documents_test)
    doc_len, avgdl = construire_stats(documents_test)
    index = construire_index_enrichi(documents_test)

    df = index["blockchain"]["df"]
    idf = idf_bm25(N, df)

    valeurs_b = [0, 0.25, 0.5, 0.75, 1.0]
    k1 = 1.2
    tf = 1

    print("Nombre de documents :", N)
    print("Longueur moyenne :", avgdl)
    print("DF blockchain :", df)

    plt.figure(figsize=(9, 5))

    for b in valeurs_b:

        scores = []

        print("\nb =", b)

        for doc_id in documents_test:

            longueur = doc_len[doc_id]

            K = k1 * (
                1 - b + b * longueur / avgdl
            )

            score = idf * (
                tf * (k1 + 1)
            ) / (tf + K)

            scores.append(score)

            print(
                doc_id,
                "| Longueur =", longueur,
                "| Score BM25 =", round(score, 4)
            )

        plt.plot(
            ["D1", "D2", "D3"],
            scores,
            marker="o",
            label=f"b = {b}"
        )

    plt.xlabel("Documents")
    plt.ylabel("Score BM25")
    plt.title("Influence de b sur la normalisation de la longueur")
    plt.legend()
    plt.grid(True)

    plt.savefig("exercice6_normalisation_b.png")
    plt.show()

    print("\nGraphique enregistre : exercice6_normalisation_b.png")



def tester_exercice7(documents, index_inverse, doc_len, avgdl, N):

    print("\n========== EXERCICE 7 ==========")

    import math

    requetes = [
        "information retrieval model",
        "vector documents queries",
        "boolean search operators",
        "TF IDF ranking",
        "dense retrieval embeddings"
    ]

    k1 = 1.2
    b = 0.75
    def recherche_tfidf(query):

        termes_query = preprocess(query)
        scores = {}
        poids_query = {}

        for terme in termes_query:
            if terme in index_inverse:
                df = index_inverse[terme]["df"]
                idf = math.log10(N / df)
                poids_query[terme] = poids_query.get(terme, 0) + idf

        for doc_id, texte in documents.items():

            tokens = preprocess(texte)
            poids_doc = {}

            for terme in set(tokens):
                if terme in index_inverse:
                    df = index_inverse[terme]["df"]
                    idf = math.log10(N / df)
                    tf = tokens.count(terme)
                    poids_doc[terme] = tf * idf

            produit = 0
            for terme, poids in poids_query.items():
                produit += poids * poids_doc.get(terme, 0)

            norme_query = math.sqrt(
                sum(poids ** 2 for poids in poids_query.values())
            )

            norme_doc = math.sqrt(
                sum(poids ** 2 for poids in poids_doc.values())
            )

            if norme_query != 0 and norme_doc != 0:
                scores[doc_id] = produit / (norme_query * norme_doc)

        return sorted(scores.items(), key=lambda x: x[1], reverse=True)

    def recherche_bm25(query):

        resultats, visites = bm25_search(
            query,
            index_inverse,
            documents,
            doc_len,
            avgdl,
            N,
            k1=k1,
            b=b,
            k=20
        )

        return resultats
    for query in requetes:

        print("\nRequete :", query)

        resultats_tfidf = recherche_tfidf(query)
        resultats_bm25 = recherche_bm25(query)

        print("\n--- Top 5 TF-IDF ---")

        for rang, (doc_id, score) in enumerate(resultats_tfidf[:5], 1):
            print(rang, doc_id, round(score, 4))

        print("\n--- Top 5 BM25 ---")
        for resultat in resultats_bm25[:5]:
            print(
                resultat["Rank"],
                resultat["DocID"],
                round(resultat["Score"], 4)
            )
def idf_tfidf(N, df_t):
    """IDF classique du TP3."""
    return math.log10(N / df_t)


def idf_bm25(N, df_t):
    """IDF BM25 : variante Lucene toujours positive."""
    return math.log(
        1 + (N - df_t + 0.5) / (df_t + 0.5)
    )


def idf_rsj(N, df_t):
    """IDF original de Robertson-Sparck Jones."""
    return math.log(
        (N - df_t + 0.5) / (df_t + 0.5)
    )



if __name__ == "__main__":

    documents = charger_documents("documents.tsv")

    N = len(documents)

    print("Nombre de documents :", N)

    if N == 0:
        print("Erreur : aucun document chargé.")
        raise SystemExit

    # Exercice 1
    doc_len, avgdl = construire_stats(documents)

    print("\n========== EXERCICE 1 ==========")

    print("\n=== 5 documents les plus courts ===")

    for doc_id, longueur in sorted(
        doc_len.items(),
        key=lambda element: (element[1], element[0])
    )[:5]:
        print(doc_id, ":", longueur, "termes")

    print("\n=== 5 documents les plus longs ===")

    for doc_id, longueur in sorted(
        doc_len.items(),
        key=lambda element: (-element[1], element[0])
    )[:5]:
        print(doc_id, ":", longueur, "termes")

    print("\nNombre total de documents N =", N)
    print("Longueur moyenne avgdl =", round(avgdl, 4))

    # Exercice 2
    print("\n========== EXERCICE 2 ==========")

    df = calculer_df(documents)

    termes_a_tester = [
        "information",
        "retrieval",
        "model",
        "vector",
        "index"
    ]

    print("\nTerme\tDF\tIDF TF-IDF\tIDF BM25\tIDF RSJ")

    for terme in termes_a_tester:

        df_t = df.get(terme, 0)

        if df_t == 0:
            print(terme, ": terme absent du corpus")
            continue

        classique = idf_tfidf(N, df_t)
        bm25 = idf_bm25(N, df_t)
        rsj = idf_rsj(N, df_t)

        print(
            f"{terme}\t{df_t}\t"
            f"{classique:.4f}\t\t"
            f"{bm25:.4f}\t\t"
            f"{rsj:.4f}"
        )

    print("\n=== Analyse de l'IDF RSJ ===")

    print("La formule RSJ devient négative lorsque DF > N/2.")
    print("La variante Lucene reste toujours positive.")



    print("\n========== EXERCICE 3 ==========")

    index_inverse = construire_index_enrichi(documents)

    print("Taille du vocabulaire :", len(index_inverse))

    requetes = [
        "information retrieval model",
        "vector documents queries",
        "boolean search operators",
        "TF IDF ranking",
        "dense retrieval embeddings"
    ]

    for numero, requete in enumerate(requetes, start=1):

        print("\nRequête", numero, ":", requete)

        resultats, nb_visites = bm25_search(
            requete,
            index_inverse,
            documents,
            doc_len,
            avgdl,
            N,
            k1=1.2,
            b=0.75,
            k=5
        )

        print("\nRank | DocID | Score | Document")

        for resultat in resultats:

            print(
                resultat["Rank"], "|",
                resultat["DocID"], "|",
                round(resultat["Score"], 4), "|",
                resultat["Document"]
            )

        print("Documents visités :", nb_visites)
        print("Documents dans le corpus :", N)
    tester_exercice4()
    tester_exercice5()
    tester_exercice6()
    tester_exercice7(documents, index_inverse, doc_len, avgdl, N)
    fichier_requetes = r"E:\FIGL2\TpIndexation\TP4\queries.tsv"

    requetes = charger_requetes(fichier_requetes)

    print("\n========== REQUÊTES ==========")

    for query_id, texte in requetes.items():
        print(query_id, ":", texte)
    
    fichier_qrels = r"E:\FIGL2\TpIndexation\TP4\qrels.tsv"

    qrels = charger_qrels(fichier_qrels)
    afficher_qrels(qrels)
    print("\nNombre de requêtes jugées :", len(qrels))
    tester_exercice9()
    print("\n========== EVALUATION DES MODELES ==========")

    classements_modeles = evaluer_modeles(
        documents,
        index_inverse,
        doc_len,
        avgdl,
        N,
        requetes,
        qrels
    )