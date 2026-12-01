
import math
import matplotlib.pyplot as plt


# ============================================================
# TP5 : SATURATION DE TF DANS BM25
# ============================================================


# ============================================================
# PARTIE A : TF SATURÉ
# ============================================================

# A1. Fonction TF saturée

def tf_sat(tf, k1=1.2, b=0.75, dl=None, avgdl=None):
    """
    Composante TF saturée de BM25.

    Si dl et avgdl ne sont pas fournis,
    on suppose que |D| = avgdl.
    """

    if dl is None or avgdl is None:
        K = k1
    else:
        K = k1 * (1 - b + b * dl / avgdl)

    if tf == 0:
        return 0.0

    return (tf * (k1 + 1)) / (tf + K)


# A2. Tableau des valeurs de TF saturé

print("\n" + "=" * 60)
print("EXERCICE A2 : TABLEAU TF SATURÉ")
print("=" * 60)

k1 = 1.2
frequences = [1, 2, 3, 5, 10, 20, 50]

print(f"\nk1 = {k1}")
print(f"Borne théorique = {k1 + 1:.4f}\n")

print(f"{'TF':<10}{'TF saturé':<18}{'Gain':<18}{'% de la borne'}")
print("-" * 65)

ancienne_valeur = None

for tf in frequences:

    valeur = tf_sat(tf, k1)

    if ancienne_valeur is None:
        gain = "-"
    else:
        gain = f"{valeur - ancienne_valeur:.4f}"

    pourcentage = valeur / (k1 + 1) * 100

    print(
        f"{tf:<10}"
        f"{valeur:<18.4f}"
        f"{gain:<18}"
        f"{pourcentage:.2f}%"
    )

    ancienne_valeur = valeur


# A3. Tracer les courbes de saturation

print("\n" + "=" * 60)
print("EXERCICE A3 : COURBES DE SATURATION")
print("=" * 60)

valeurs_k1 = [0.5, 1.2, 2.0, 10]

tf_values = range(0, 31)

plt.figure(figsize=(10, 6))

# TF brut
plt.plot(
    tf_values,
    tf_values,
    label="TF brut",
    color="black",
    linestyle="-"
)

for k1_test in valeurs_k1:

    valeurs = [
        tf_sat(tf, k1_test)
        for tf in tf_values
    ]

    plt.plot(
        tf_values,
        valeurs,
        label=f"BM25 k1={k1_test}"
    )

    # Borne théorique
    plt.axhline(
        y=k1_test + 1,
        linestyle=":",
        alpha=0.6,
        label=f"Borne k1={k1_test}"
    )

plt.title("Saturation de la fréquence TF dans BM25")
plt.xlabel("Fréquence du terme (TF)")
plt.ylabel("Valeur TF saturée")
plt.legend()
plt.grid(True)
plt.savefig("exercice_A3_saturation.png")
plt.show()


# Vérification avec k1 = 0.01

print("\nVérification avec k1 = 0.01")

for tf in [1, 2, 3, 5, 10, 20]:
    print(
        f"TF = {tf:<3} "
        f"TF saturé = {tf_sat(tf, k1=0.01):.4f}"
    )

print("\nInterprétation A3 :")
print("- Quand k1 est petit, la saturation est rapide.")
print("- Quand k1 augmente, la courbe se rapproche du TF brut.")
print("- Pour k1 proche de 0, TF saturé tend vers 1 pour TF >= 1.")
print("- Le modèle booléen ressemble le plus à la courbe k1 = 0.5.")
print("- La courbe k1 = 10 ressemble le plus au TF brut.")


# A4. Vérification mathématique de la saturation

print("\n" + "=" * 60)
print("EXERCICE A4 : VÉRIFICATION MATHÉMATIQUE")
print("=" * 60)

k1 = 1.2
KD = k1

print("\nLa formule est :")
print("TF_sat = TF * (k1 + 1) / (TF + KD)")

print("\nLa moitié de la borne est atteinte lorsque TF = KD.")

tf_moitie = KD

resultat_moitie = tf_sat(tf_moitie, k1)

print(f"KD = {KD}")
print(f"TF = {tf_moitie}")
print(f"TF saturé = {resultat_moitie:.4f}")
print(f"Moitié de la borne = {(k1 + 1) / 2:.4f}")


# Vérification pour p = 0.5 et p = 0.9

print("\nVérification pour p = 0.5 et p = 0.9")

for p in [0.5, 0.9]:

    tf_calcul = KD * p / (1 - p)

    valeur = tf_sat(tf_calcul, k1)

    borne = k1 + 1

    print(f"\np = {p}")
    print(f"TF calculé = {tf_calcul:.4f}")
    print(f"TF saturé = {valeur:.4f}")
    print(f"Fraction de la borne = {valeur / borne * 100:.2f}%")


# A5. Effet de la longueur du document

print("\n" + "=" * 60)
print("EXERCICE A5 : EFFET DE LA LONGUEUR")
print("=" * 60)

k1 = 1.2
b = 0.75
tf = 3
avgdl = 100

# Document court
dl_court = 50

score_court = tf_sat(
    tf,
    k1,
    b,
    dl_court,
    avgdl
)

# Document long
dl_long = 200

score_long = tf_sat(
    tf,
    k1,
    b,
    dl_long,
    avgdl
)

print(f"TF = {tf}")
print(f"k1 = {k1}")
print(f"b = {b}")
print(f"avgdl = {avgdl}")

print(f"\nDocument court : |D| = {dl_court}")
print(f"TF saturé = {score_court:.4f}")

print(f"\nDocument long : |D| = {dl_long}")
print(f"TF saturé = {score_long:.4f}")

print("\nInterprétation :")
print("La saturation est plus rapide dans le document court.")
print("Le document long est davantage pénalisé par la normalisation.")
print("Cela permet de tenir compte de la longueur des documents.")


# ============================================================
# PARTIE B : COMPARAISON TF-IDF ET BM25
# ============================================================

# B1. Corpus donné dans le sujet

CORPUS = {

    "D1": "blockchain " * 20,

    "D2": (
        "la blockchain renforce la sécurité des transactions "
        "car la sécurité repose sur une blockchain distribuée "
        "et un consensus entre les nœuds du réseau"
    ),

    "D3": (
        "la sécurité des réseaux informatiques repose sur "
        "le chiffrement les pare-feu et la surveillance des accès"
    ),

    "D4": (
        "le football est un sport collectif très populaire "
        "en tunisie et dans le monde entier"
    ),

    "D5": (
        "la recette du couscous tunisien demande de la semoule "
        "des légumes et de la viande"
    )
}

REQUETE = ["blockchain", "sécurité"]


# Tokenisation demandée : texte.split()

def tokeniser(texte):
    return texte.split()


# Préparer les documents

DOCUMENTS = {
    doc_id: tokeniser(texte)
    for doc_id, texte in CORPUS.items()
}

N = len(DOCUMENTS)

LONGUEURS = {
    doc_id: len(termes)
    for doc_id, termes in DOCUMENTS.items()
}

AVGDL = sum(LONGUEURS.values()) / N


# Calculer la fréquence d'un terme dans un document

def calculer_tf(terme, document):
    return document.count(terme)


# Calculer df : nombre de documents contenant un terme

def calculer_df(terme):
    return sum(
        1 for document in DOCUMENTS.values()
        if terme in document
    )


# IDF selon la formule BM25 du sujet

def calculer_idf(terme):

    df = calculer_df(terme)

    return math.log(
        1 + (N - df + 0.5) / (df + 0.5)
    )


# B2. Afficher les longueurs et les IDF

print("\n" + "=" * 60)
print("EXERCICE B2 : CORPUS ET IDF")
print("=" * 60)

print("\nLongueur des documents :")

for doc_id, longueur in LONGUEURS.items():
    print(f"{doc_id} : {longueur} termes")

print(f"\nNombre de documents : {N}")
print(f"Longueur moyenne avgdl : {AVGDL:.4f}")

print("\nIDF des termes de la requête :")

for terme in REQUETE:
    print(f"{terme} : {calculer_idf(terme):.4f}")


# TF-IDF : TF brut * IDF BM25
# Cette partie utilise la fréquence brute pour illustrer
# le problème du bourrage de mots-clés.

def score_tfidf(document):

    score = 0.0

    for terme in REQUETE:

        tf = calculer_tf(
            terme,
            document
        )

        idf = calculer_idf(terme)

        score += tf * idf

    return score


# BM25 complet

def score_bm25(
    document,
    k1=1.2,
    b=0.75,
    avgdl=None
):

    if avgdl is None:
        avgdl = AVGDL

    dl = len(document)

    score = 0.0

    for terme in REQUETE:

        tf = calculer_tf(
            terme,
            document
        )

        idf = calculer_idf(terme)

        score += idf * tf_sat(
            tf,
            k1,
            b,
            dl,
            avgdl
        )

    return score


# Afficher les scores et les classements

def afficher_classement(scores, nom_modele):

    classement = sorted(
        scores.items(),
        key=lambda element: element[1],
        reverse=True
    )

    print(f"\nClassement {nom_modele} :")

    for rang, (doc_id, score) in enumerate(
        classement,
        start=1
    ):

        print(
            f"{rang}. {doc_id} "
            f"-> Score = {score:.4f}"
        )

    return classement


# Calcul TF-IDF

scores_tfidf = {
    doc_id: score_tfidf(document)
    for doc_id, document in DOCUMENTS.items()
}

# Calcul BM25

scores_bm25 = {
    doc_id: score_bm25(document)
    for doc_id, document in DOCUMENTS.items()
}

classement_tfidf = afficher_classement(
    scores_tfidf,
    "TF-IDF"
)

classement_bm25 = afficher_classement(
    scores_bm25,
    "BM25"
)

print("\nInterprétation B2 :")
print("TF-IDF utilise la fréquence brute du terme.")
print("BM25 limite l'effet des répétitions grâce à la saturation.")
print("D1 est un document spam contenant 20 répétitions de blockchain.")
print("D2 est le document pertinent pour les deux termes de la requête.")


# B3. Recalculer le classement avec plusieurs valeurs de k1

print("\n" + "=" * 60)
print("EXERCICE B3 : INFLUENCE DE K1")
print("=" * 60)

valeurs_k1 = [0.01, 0.5, 1.2, 2, 5, 10, 50]

for k1_test in valeurs_k1:

    scores = {
        doc_id: score_bm25(
            document,
            k1=k1_test,
            b=0.75
        )
        for doc_id, document in DOCUMENTS.items()
    }

    classement = sorted(
        scores.items(),
        key=lambda element: element[1],
        reverse=True
    )

    print(f"\nk1 = {k1_test}")

    for rang, (doc_id, score) in enumerate(
        classement,
        start=1
    ):

        print(
            f"{rang}. {doc_id} "
            f"-> {score:.4f}"
        )

    rang_d1 = next(
        rang for rang, (doc_id, score) in enumerate(
            classement,
            start=1
        )
        if doc_id == "D1"
    )

    rang_d2 = next(
        rang for rang, (doc_id, score) in enumerate(
            classement,
            start=1
        )
        if doc_id == "D2"
    )

    if rang_d1 < rang_d2:
        print("D1 passe devant D2.")
    else:
        print("D1 reste derrière D2.")


# B4. Modifier le nombre de répétitions de D1

print("\n" + "=" * 60)
print("EXERCICE B4 : BOURRAGE DE MOTS-CLÉS")
print("=" * 60)

repetitions = [1, 5, 20, 100, 1000]

k1 = 1.2
b = 0.75

# IDF calculé sur le corpus initial
idf_blockchain = calculer_idf("blockchain")

borne_theorique = idf_blockchain * (k1 + 1)

print(
    f"\nBorne théorique de D1 = "
    f"IDF(blockchain) * (k1 + 1)"
)

print(f"Borne théorique = {borne_theorique:.4f}")

print(
    f"\n{'Répétitions':<15}"
    f"{'Score D1':<18}"
    f"{'Score D2':<18}"
    f"{'avgdl':<12}"
)

print("-" * 63)

for n in repetitions:

    # Remplacer D1 par n répétitions
    corpus_test = CORPUS.copy()

    corpus_test["D1"] = "blockchain " * n

    documents_test = {
        doc_id: tokeniser(texte)
        for doc_id, texte in corpus_test.items()
    }

    # Nouvelle longueur moyenne
    avgdl_test = sum(
        len(document)
        for document in documents_test.values()
    ) / N

    # IDF identique au corpus initial
    # Le nombre de documents contenant chaque terme
    # reste le même.

    document_d1 = documents_test["D1"]
    document_d2 = documents_test["D2"]

    score_d1 = 0.0
    score_d2 = 0.0

    for terme in REQUETE:

        idf = calculer_idf(terme)

        tf_d1 = calculer_tf(
            terme,
            document_d1
        )

        tf_d2 = calculer_tf(
            terme,
            document_d2
        )

        score_d1 += idf * tf_sat(
            tf_d1,
            k1,
            b,
            len(document_d1),
            avgdl_test
        )

        score_d2 += idf * tf_sat(
            tf_d2,
            k1,
            b,
            len(document_d2),
            avgdl_test
        )

    print(
        f"{n:<15}"
        f"{score_d1:<18.4f}"
        f"{score_d2:<18.4f}"
        f"{avgdl_test:<12.2f}"
    )


print("\nInterprétation B4 :")
print("- Le score de D1 augmente puis se rapproche d'une limite.")
print("- Il ne dépasse pas sa borne théorique.")
print("- Le score de D2 peut changer même si son texte reste identique.")
print("- Cela vient de la modification de avgdl.")


# B5. Refaire B3 avec différentes valeurs de b

print("\n" + "=" * 60)
print("EXERCICE B5 : INFLUENCE DE B")
print("=" * 60)

valeurs_b = [0, 0.75, 1]

k1 = 1.2

for b_test in valeurs_b:

    scores = {
        doc_id: score_bm25(
            document,
            k1=k1,
            b=b_test
        )
        for doc_id, document in DOCUMENTS.items()
    }

    classement = sorted(
        scores.items(),
        key=lambda element: element[1],
        reverse=True
    )

    print(f"\nb = {b_test}")

    for rang, (doc_id, score) in enumerate(
        classement,
        start=1
    ):

        print(
            f"{rang}. {doc_id} "
            f"-> {score:.4f}"
        )


print("\nInterprétation B5 :")
print("- b = 0 : aucune normalisation par la longueur.")
print("- b = 0.75 : normalisation partielle.")
print("- b = 1 : normalisation complète selon la longueur.")
print("- Le paramètre b agit sur la pénalisation des documents longs.")
print("- Le paramètre k1 contrôle directement la saturation de TF.")



