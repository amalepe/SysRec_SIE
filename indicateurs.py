import numpy as np
from scipy.stats import ttest_ind
from collections import Counter
from moteur import N, items, sim, K


def mean(a):
    return round(float(np.mean(a)), 4) if len(a) else None


def fraction(a, b):
    return round(a / b, 4) if b else None


def cohorte(users):
    events = [e for u in users for e in u["events"]]
    clicks = [e for e in events if e["kind"] == "click"]
    done = [e for e in events if e["kind"] == "done"]
    gains, traps, opportunities, hits = [], 0, 0, 0
    for u in users:
        for i in u["history"]:
            ev = [e for e in u["events"] if e["i"] == i]
            quiz = [e["v"] for e in ev if e["kind"] == "quiz"]
            if len(quiz) == 2:
                gains.append(quiz[1] - quiz[0])
            if any(e["kind"] == "rating" and e["v"] <= 2 for e in ev):
                traps += 1
            if any(e["kind"] == "rating" and e["v"] >= 4 for e in ev):
                opportunities += 1
                hits += int(any(e["kind"] == "done" for e in ev))
    return {
        "Inscrits": len(users),
        "Actifs": sum(bool(u["events"]) for u in users),
        "Interactions": len(events),
        "Clics": len(clicks),
        "Complétion / clic": fraction(len(done), len(clicks)),
        "Durée moyenne (s)": mean([e["v"] for e in done]),
        "Gain quiz (2e − 1er)": mean(gains),
        "Quiz appariés": len(gains),
        "Satisfaction / 5": mean([e["v"] for e in events if e["kind"] == "rating"]),
        "Disciplines par lecteur": mean(
            [
                len({items[i]["theme"] for i in u["history"]})
                for u in users
                if u["history"]
            ]
        ),
        "Clics avec note ≤ 2": traps,
        "Parité · au moins une fin": mean(
            [any(e["kind"] == "done" for e in u["events"]) for u in users]
        ),
        "Opportunité · fin si note ≥ 4": fraction(hits, opportunities),
    }


def qualite(liste, pertinents):
    """Rangs à partir de 1. Une fiche pertinente vaut un point."""
    positions = [rang for rang, i in enumerate(liste, 1) if i in pertinents]
    dcg = sum(1 / np.log2(rang + 1) for rang in positions)
    ideal = sum(1 / np.log2(rang + 1) for rang in range(1, min(K, len(pertinents)) + 1))
    return {
        "Precision@5": len(positions) / K,
        "Recall@5": fraction(len(positions), len(pertinents)),
        "nDCG@5": dcg / ideal if ideal else 0,
        "HR@5": int(bool(positions)),
        "MRR@5": 1 / positions[0] if positions else 0,
    }


def evaluer(profils, groupe):
    lignes, distances, nouveautes, taux = [], [], [], []
    exposes = set()
    for profil in profils:
        if profil["arm"] != groupe or not profil["logs"]:
            continue
        # Fiches terminées ou appréciées, avec leur date d'ouverture.
        positifs = set()
        fins = 0
        for e in profil["events"]:
            if e["kind"] == "done":
                fins += 1
                positifs.add(e["i"])
            if e["kind"] == "rating" and e["v"] >= 4:
                positifs.add(e["i"])
        taux.append(fins / max(1, len(profil["history"])))
        clics = [e for e in profil["events"] if e["kind"] == "click"]
        for log in profil["logs"]:
            liste = log[groupe]
            exposes.update(liste)
            for i in liste:
                nouveautes.append(log["novelty"][i])
                for j in liste:
                    if i < j:
                        distances.append(1 - sim[i, j])
            if len(liste) == K:
                futurs = {e["i"] for e in clics if e["t"] >= log["t"]}
                lignes.append(qualite(liste, futurs & positifs))

    bilan = {"Listes complètes": len(lignes)}
    for nom in qualite([], set()):
        valeurs = [l[nom] for l in lignes if l[nom] is not None]
        bilan[nom] = mean(valeurs)
    bilan["ILD"] = mean(distances)
    bilan["Couverture"] = fraction(len(exposes), N)
    bilan["Nouveauté (bits)"] = mean(nouveautes)
    bilan["Participants exposés"] = len(taux)
    bilan["Complétion moyenne"] = mean(taux)
    return bilan, taux


def comparer(a, b):
    t = p = d = None
    if min(len(a), len(b)) >= 2:
        somme = (len(a) - 1) * np.var(a, ddof=1) + (len(b) - 1) * np.var(b, ddof=1)
        ecart = np.sqrt(somme / (len(a) + len(b) - 2))
        if ecart > 0:
            test = ttest_ind(b, a, equal_var=False)
            t, p = float(test.statistic), float(test.pvalue)
            d = float((np.mean(b) - np.mean(a)) / ecart)
    return {"t": t, "p bilatérale": p, "d de Cohen": d}


def derive(valeurs):
    """Comparer les deux dernières fenêtres de vingt observations."""
    if len(valeurs) < 40:
        return "Données insuffisantes"
    a = Counter(valeurs[-40:-20])
    b = Counter(valeurs[-20:])
    distance = sum(abs(a[k] - b[k]) for k in a.keys() | b.keys()) / 40
    statut = "Alerte" if distance > 0.3 else "Stable"
    return f"{statut} ({distance:.2f})"


def fenetres_latence(logs, cfg):
    """Les trois fenêtres sont indépendantes et limitées à 100 observations."""
    from math import isfinite

    def nombre(x):
        try:
            v = float(x)
        except (TypeError, ValueError, OverflowError):
            return None
        return v if isfinite(v) and v >= 0 else None

    debut = nombre(cfg.get("etl"))
    revision = cfg.get("rev")
    toutes, recentes, actives = [], [], []
    for trace in logs:
        t, ms = nombre(trace.get("t")), nombre(trace.get("ms"))
        if t is None or ms is None:
            continue
        toutes.append((t, ms))
        if not trace.get("phases"):
            continue
        recentes.append((t, ms))
        if (debut and t >= debut and revision is not None
                and str(trace.get("rev")) == str(revision)):
            actives.append((t, ms))

    def dernieres(lignes):
        lignes.sort(key=lambda ligne: ligne[0])
        return [ms for _, ms in lignes[-100:]]

    return dernieres(toutes), dernieres(recentes), dernieres(actives)


def resume_latence(ms):
    from statistics import mean as moyenne
    p95 = None
    if ms:
        valeurs = sorted(ms)
        i, reste = divmod(95 * (len(valeurs) - 1), 100)
        p95 = valeurs[i]
        if reste:
            p95 += (valeurs[i + 1] - valeurs[i]) * reste / 100
    p50 = float(np.median(ms)) if ms else None
    return {
        "N": len(ms),
        "Moyenne ms": round(moyenne(ms), 2) if ms else None,
        "P50 ms": round(p50, 2) if p50 is not None else None,
        "P50 sous 50 ms": None if p50 is None else ("Oui" if p50 < 50 else "Non"),
        "P95 ms": round(p95, 2) if ms else None,
        "P95 sous 100 ms": None if p95 is None else ("Oui" if p95 < 100 else "Non"),
    }


def indicateurs(users, cfg, http=None):
    from datetime import datetime, timezone

    result = {"Terrain": cohorte(users)}
    for nom in ["TN", "TA"]:
        result[nom] = cohorte([u for u in users if u["cohort"] == nom])
    result["A · Popularité thématique"], a = evaluer(users, "A")
    result["B · Hybride"], b = evaluer(users, "B")
    result["Student · B − A"] = comparer(a, b)

    exposition = Counter()
    logs, events = [], []
    for u in users:
        events.extend(u["events"])
        logs.extend(u["logs"])
        for ligne in u["logs"]:
            for i in ligne[u["arm"]]:
                exposition[items[i]["theme"]] += 1
    result["Expositions par discipline"] = dict(exposition)
    # Fenêtre glissante indépendante du déploiement, de l'ETL et de la
    # révision active. Elle reste calculable même si l'ETL est invalidé.
    toutes, instrumentees, _ = fenetres_latence(logs, cfg)
    if instrumentees:
        courant = resume_latence(instrumentees)
        periode = "historique instrumenté"
    else:
        # Les anciennes mesures sans détail de phases restent exploitables,
        # mais sont distinguées des mesures instrumentées pour le rapport.
        courant = resume_latence(toutes)
        periode = "historique ancien" if toutes else "historique instrumenté"
    date = "Non lancé"
    if cfg.get("etl"):
        date = datetime.fromtimestamp(cfg["etl"], timezone.utc).strftime("%d/%m %H:%M")

    # N'afficher une durée ETL que si elle correspond exactement à l'état actif.
    mesure = cfg.get("mesure_etl") or {}
    duree = None
    if (cfg.get("etl") is not None and mesure.get("etl") == cfg["etl"]
            and mesure.get("rev") == cfg.get("rev")):
        duree = mesure.get("duree_s")

    http = http or {}
    total_http = http.get("total", 0)
    erreurs_http = http.get("5xx", 0)
    taux_http = round(100 * erreurs_http / total_http, 4) if total_http else None

    result["Service"] = {
        "Période des latences": periode,
        "Recommandations mesurées (max. 100)": courant["N"],
        "Latence médiane P50 (ms)": courant["P50 ms"],
        "P50 sous 50 ms": courant["P50 sous 50 ms"] or "En attente",
        "Latence moyenne (ms)": courant["Moyenne ms"],
        "Latence P95 (ms)": courant["P95 ms"],
        "P95 sous 100 ms": courant["P95 sous 100 ms"] or "En attente",
        "Réponses HTTP observées": total_http,
        "Erreurs HTTP 5xx": erreurs_http,
        "Taux d’erreur HTTP 5xx (%)": (
            "< 0,0001" if erreurs_http and taux_http == 0 else taux_http
        ),
        "Objectif 0 % d’erreur": (
            "En attente" if not total_http else ("Oui" if erreurs_http == 0 else "Non")
        ),
    }
    result["Dernier ETL et entraînement"] = {
        "Dernier ETL (UTC)": date,
        "Durée du cycle ETL (s)": duree,
        "Transitions ETL": cfg["samples"],
        "SASRec disponible": "Oui" if cfg["samples"] >= 10 else "Non",
    }
    hits = [l["hit"] for l in logs if isinstance(l.get("hit"), bool)]
    result["Détails techniques"] = {
        "Listes générées": len(logs),
        "Taux d’utilisation du cache (%)": (
            round(100 * sum(hits) / len(hits), 2) if hits else None
        ),
        "λ": cfg["lam"],
    }
    events.sort(key=lambda e: e["t"])
    result["Dérive · indices"] = {
        "Données": derive([e["kind"] for e in events]),
        "Caractéristiques": derive(
            [items[e["i"]]["theme"] for e in events if e["kind"] == "click"]
        ),
        "Concept · proxy": derive(
            [e["v"] >= 4 for e in events if e["kind"] == "rating"]
        ),
    }
    return result
