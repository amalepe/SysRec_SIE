from moteur import recommander, items, N, transfert

# Charger SASRec avec transfert des poids
modele = transfert()

profil = {
    "history": [0, 1],
    "topics": [items[0]["theme"]]
}

resultat = recommander(
    profil,
    modele=modele,
    lam=0.5,
    pop=[0] * N
)

print("Mode :", resultat["mode"])

print("\nRessources déjà consultées :")
for i in profil["history"]:
    print(items[i]["title"])

print("\nRecommandations du groupe B :")
for i in resultat["B"]:
    print(items[i]["title"])
