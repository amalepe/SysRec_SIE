import asyncio
import logging
import os
import secrets
import time
from contextlib import asynccontextmanager
from threading import Lock
from typing import Literal

import torch
from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Depends, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import database as db
from moteur import items, ids, N, themes, recommander, charger, root, sim, sequence
from indicateurs import indicateurs

password = os.environ["ADMIN_PASSWORD"]
if len(password) < 12:
    raise RuntimeError("ADMIN_PASSWORD doit contenir au moins 12 caractères")
cache = {}
CACHE_TTL_SECONDS = 120

# Les compteurs HTTP sont locaux au processus : aucun accès SQL par requête.
compteurs_http = {"total": 0, "5xx": 0}
verrou_http = Lock()
verrou_etl = Lock()


def enregistrer_statut_http(statut):
    with verrou_http:
        compteurs_http["total"] += 1
        if 500 <= statut < 600:
            compteurs_http["5xx"] += 1


def mesures_http():
    with verrou_http:
        return compteurs_http.copy()


class SuiviHTTP:
    """Compter chaque réponse HTTP une fois, y compris les erreurs non gérées."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        compte = False

        async def suivre_envoi(message):
            nonlocal compte
            await send(message)
            if message["type"] == "http.response.start" and not compte:
                enregistrer_statut_http(message["status"])
                compte = True

        try:
            await self.app(scope, receive, suivre_envoi)
        except Exception:
            # ServerErrorMiddleware de FastAPI renvoie un 500 si la réponse
            # n'a pas commencé. Ne pas compter deux fois une réponse déjà émise.
            if not compte:
                enregistrer_statut_http(500)
            raise


def intervalle_prechauffage():
    """60 secondes par défaut. La valeur 0 coupe uniquement la tâche périodique."""
    try:
        valeur = int(os.getenv("SMARTREC_WARMUP_SECONDS", "60"))
        if valeur == 0 or 15 <= valeur <= 3600:
            return valeur
    except ValueError:
        pass
    logging.getLogger(__name__).warning(
        "SMARTREC_WARMUP_SECONDS invalide (0 ou 15 à 3600). Tâche désactivée."
    )
    return 0


def passage_periodique():
    """Une lecture légère et, si la révision correspond, une inférence en mémoire."""
    # Vérifier la révision dans le même aller-retour SQL que le test de connexion.
    # Libérer la connexion avant de lancer PyTorch.
    with db.pool.connection(timeout=0.25) as c:
        ligne = c.execute("SELECT 1, config->>'rev' FROM sie_state WHERE id=1").fetchone()
    if not ligne or not verrou.acquire(blocking=False):
        return False
    try:
        modele = memoire.get("modele")
        if modele is None or str(memoire.get("revision")) != ligne[1]:
            return False
    finally:
        verrou.release()
    # Aucun profil, aucune recommandation envoyée, aucune mise à jour du cache.
    with torch.inference_mode():
        modele(torch.tensor([sequence([0])], dtype=torch.long))
    return True


async def boucle_prechauffage(arret, intervalle):
    premier = True
    while not arret.is_set():
        try:
            await asyncio.wait_for(arret.wait(), timeout=intervalle)
            break
        except asyncio.TimeoutError:
            pass
        if arret.is_set():
            break
        try:
            actif = await run_in_threadpool(passage_periodique)
            if premier:
                print("SmartRec warmup: SQL OK, SASRec " +
                      ("OK" if actif else "ignore (modele indisponible ou occupe)"), flush=True)
                premier = False
        except Exception as exc:
            logging.getLogger(__name__).warning(
                "SmartRec warmup: passage ignore (%s)", type(exc).__name__
            )


@asynccontextmanager
async def lifespan(app):
    db.initialiser()
    arret = asyncio.Event()
    tache = None
    try:
        await run_in_threadpool(prechauffer_sasrec)
        intervalle = intervalle_prechauffage()
        app.state.intervalle_prechauffage = intervalle
        print(f"SmartRec warmup: intervalle={intervalle}s", flush=True)
        if intervalle:
            tache = asyncio.create_task(boucle_prechauffage(arret, intervalle))
        yield
    finally:
        arret.set()
        try:
            if tache is not None:
                await tache
        finally:
            db.pool.close()


app = FastAPI(title="SysRec SIE", lifespan=lifespan)
@app.middleware("http")
async def gestion_cache(request, call_next):
    response = await call_next(request)

    if request.url.path in ["/", "/admin", "/style.css"]:
        response.headers["Cache-Control"] = "no-store"

    return response


app.add_middleware(SuiviHTTP)


@app.get("/SmartRec.png")
def logo():
    return FileResponse(root / "SmartRec.png")

def verifier(condition, message="Accès refusé", code=403):
    if not condition:
        raise HTTPException(code, message)


def admin(authorization: str = Header("")):
    attendu = "Bearer " + password
    verifier(secrets.compare_digest(authorization.encode(), attendu.encode()))


def etudiant(c, uid, cle):
    profil = db.identifier(c, uid, cle)
    verifier(profil is not None)
    return profil


@app.get("/")
def accueil():
    return FileResponse(root / "index.html")


@app.get("/admin")
def tableau():
    return FileResponse(root / "admin.html")


@app.get("/style.css")
def style():
    return FileResponse(root / "style.css")


@app.get("/health")
def sante():
    with db.pool.connection() as c:
        c.execute("SELECT 1")
    return {"ok": True, "themes": themes}


class Profil(BaseModel):
    cohort: Literal["TN", "TA"]
    topics: list[str] = Field(min_length=1, max_length=5)
    consent: bool


@app.post("/register")
def inscription(p: Profil):
    verifier(
        p.consent and set(p.topics) <= set(themes),
        "Choisissez vos thèmes et confirmez votre accord.",
        422,
    )
    uid = secrets.token_hex(10)
    cle = secrets.token_urlsafe(32)
    profil = dict(
        uid=uid,
        cohort=p.cohort,
        topics=p.topics,
        consent=time.time(),
        version=db.version,
        arm=secrets.choice("AB"),
        history=[],
        refused=[],
        logs=[],
        events=[],
        revision=0,
    )
    db.inscrire(profil, cle)
    return {"uid": uid, "key": cle}


@app.delete("/profile/{uid}")
def effacer(uid: str, authorization: str = Header("")):
    with db.pool.connection() as c:
        etudiant(c, uid, authorization)
        db.supprimer(c, uid)
        cache.pop(uid, None)
        with verrou:
            memoire.clear()
    return {"deleted": True}


memoire = {}
verrou = Lock()


def modele_actif(c, revision):
    with verrou:
        if memoire.get("revision") != revision:
            ligne = c.execute(
                "SELECT weights FROM sie_state WHERE id=1 AND config->>'rev'=%s",
                (str(revision),),
            ).fetchone()
            if not ligne:
                return None
            memoire.update(revision=revision, modele=charger(ligne[0]))
        return memoire["modele"]


def prechauffer_sasrec():
    """Préparer la révision active sans créer de visite ni modifier les métriques."""
    debut = time.perf_counter()
    try:
        with db.pool.connection() as c:
            revision = db.etat(c)["rev"]
            modele = modele_actif(c, revision)
        if modele is None:
            print("SASRec : préchauffage ignoré, aucun modèle actif.", flush=True)
            return

        # Même forme et même encodage que pour une vraie consultation.
        with torch.inference_mode():
            modele(torch.tensor([sequence([0])], dtype=torch.long))
        duree = (time.perf_counter() - debut) * 1000
        print(f"SASRec : préchauffage terminé (rev={revision}, {duree:.1f} ms).", flush=True)
    except Exception as erreur:
        # Une optimisation facultative ne doit pas invalider un ETL déjà validé.
        logging.getLogger(__name__).warning(
            "Préchauffage SASRec indisponible (%s).", type(erreur).__name__
        )


def signature_liste(profil, config):
    return (config["rev"], config["lam"], tuple(profil["history"]),
            tuple(profil.get("refused", [])), tuple(profil["topics"]))


def preparer_liste(entree, profil):
    """Après le clic, sans écriture, sans exposition, sans connexion SQL."""
    try:
        config = entree["config"]
        with verrou:
            if memoire.get("revision") != config["rev"]:
                return
            modele = memoire.get("modele")
        if modele is None or cache.get(profil["uid"]) is not entree:
            return
        debut = time.perf_counter()
        listes = recommander(profil, modele, config["lam"], config["pop"])
        # Modifier uniquement l'objet d'origine. Une suppression, un nouveau
        # classement ou un refus ne peuvent pas être annulés par cette tâche.
        entree["preparee"] = (signature_liste(profil, config), time.time()+CACHE_TTL_SECONDS, listes)
        ms = (time.perf_counter()-debut)*1000
        if ms >= 100:
            print(f"precalcul lent ms={ms:.2f}", flush=True)
    except Exception as exc:
        logging.getLogger(__name__).warning("Préparation ignorée (%s)", type(exc).__name__)


def classement(c, profil, config, phases):
    uid = profil["uid"]
    signature = signature_liste(profil, config)
    ancien = cache.get(uid)
    if ancien:
        if ancien["signature"] == signature and ancien["fin"] > time.time():
            return ancien["listes"], True
        pret = ancien.get("preparee")
        if pret and pret[0] == signature and pret[1] > time.time():
            phases["precalcul"] = 1
            cache[uid] = dict(signature=signature, fin=pret[1], listes=pret[2], config=config)
            return pret[2], True
    depart = time.perf_counter()
    modele = modele_actif(c, config["rev"])
    phases["modele"] = (time.perf_counter() - depart) * 1000
    listes = recommander(profil, modele, config["lam"], config["pop"], phases=phases)
    cache[uid] = dict(signature=signature, fin=time.time()+CACHE_TTL_SECONDS, listes=listes, config=config)
    return listes, False


def expliquer(i, profil):
    theme = items[i]["theme"]
    if profil["arm"] == "B" and profil["history"]:
        proche = max(profil["history"][-10:], key=lambda j: sim[i, j])
        if sim[i, proche] > 0.1:
            return "Proche de votre lecture « " + items[proche]["title"] + " »."
    if theme in profil["topics"]:
        return "Vous avez choisi le thème « " + theme + " »."
    return "Pour découvrir un autre thème de votre parcours."


@app.get("/recommend/{user_id}")
def recommandations(user_id: str, response: Response, authorization: str = Header("")):
    debut = time.perf_counter()
    response.headers["Cache-Control"] = "no-store"
    with db.pool.connection() as c:
        connexion = time.perf_counter()
        profil, config = db.contexte(c, user_id, authorization)
        verifier(profil is not None)
        lecture = time.perf_counter()
        phases = dict(pool=(connexion-debut)*1000, lecture=(lecture-connexion)*1000)
        listes, hit = classement(c, profil, config, phases)
        classement_fini = time.perf_counter()
        phases["classement"] = (classement_fini-lecture)*1000
        cartes = []
        for i in listes[profil["arm"]]:
            r = items[i]
            cartes.append(
                dict(
                    id=ids[i],
                    title=r["title"],
                    theme=r["theme"],
                    reason=expliquer(i, profil),
                )
            )
        # Historique d'affichage uniquement : aucun nouvel événement ni changement de classement.
        terminees = {e["i"] for e in profil["events"] if e["kind"] == "done"}
        cours = [
            dict(id=ids[i], title=items[i]["title"], theme=items[i]["theme"],
                 completed=i in terminees)
            for i in reversed(profil["history"])
        ]
        ref = secrets.token_hex(8)
        log = dict(
            **listes,
            t=time.time(),
            ref=ref,
            hit=hit,
            deploiement=os.getenv("RAILWAY_DEPLOYMENT_ID") or None,
            lam=config["lam"],
            rev=config["rev"]
        )
        preparation = time.perf_counter()
        indice = db.ajouter_log(c, user_id, log)
        ecriture = time.perf_counter()
        # La liste doit être durable avant que son identifiant soit envoyé.
        c.commit()
        valide = time.perf_counter()
    fin = time.perf_counter()
    phases.update(cartes=(preparation-classement_fini)*1000,
                  ecriture=(ecriture-preparation)*1000, commit=(valide-ecriture)*1000, retour_pool=(fin-valide)*1000)
    db.latence(user_id, indice, (fin-debut)*1000,
               {k: round(v, 3) for k, v in phases.items()})
    total = (time.perf_counter()-debut)*1000
    if total >= 100:
        print(f"recommend total_ms={total:.2f} mesure_ms={(fin-debut)*1000:.2f} "
              f"journal_ms={(time.perf_counter()-fin)*1000:.2f} cache={hit} "
              f"commit_ms={phases['commit']:.2f} retour_pool_ms={phases['retour_pool']:.2f} "
              f"sasrec_ms={phases.get('sasrec', 0):.2f}", flush=True)
    return dict(ref=ref, cards=cartes, read=len(profil["history"]), total=N, courses=cours)


class Event(BaseModel):
    uid: str
    ref: str
    item: str
    kind: Literal["click", "quiz", "rating", "done", "not_interested"]
    value: int = 0
    answer: str = ""


@app.post("/feedback")
def feedback(e: Event, background_tasks: BackgroundTasks, authorization: str = Header("")):
    with db.pool.connection() as c:
        u = etudiant(c, e.uid, authorization)
        log = next((x for x in u["logs"] if x["ref"] == e.ref), None)
        verifier(log and e.item in ids and ids.index(e.item) in log[u["arm"]])
        i = ids.index(e.item)

        # Feedback négatif : pas besoin d'avoir ouvert la fiche.
        if e.kind == "not_interested":
            refuses = u.setdefault("refused", [])

            if i not in refuses:
                refuses.append(i)
                db.enregistrer(c, u)

            cache.pop(e.uid, None)
            return {"ok": True}

        r = items[i]
        events = [x for x in u["events"] if x["i"] == i]
        now = time.time()
        result = {}
        v = e.value
        if e.kind == "click":
            result = dict(
                lesson=r["lesson"],
                question=r["question"],
                answers=secrets.SystemRandom().sample([r["correct"], r["wrong"]], 2),
            )
            if events:
                return result
            u["history"].append(i)
            v = 1
        else:
            verifier(
                events and events[0]["ref"] == e.ref,
                "Ouvrez la fiche depuis sa liste initiale",
                409,
            )
            prev = [x for x in events if x["kind"] == e.kind]
            if e.kind == "quiz":
                verifier(v in (0, 1) and len(prev) < 2, "Deux essais maximum", 409)
                # Le navigateur transmet la réponse sous forme de texte via le champ answer.
                verifier(e.answer in (r["correct"], r["wrong"]))
                v = int(e.answer == r["correct"])
                result = dict(correct=bool(v), attempt=len(prev) + 1)
            else:
                verifier(not prev, "Déjà enregistré", 409)
                if e.kind == "rating":
                    verifier(1 <= v <= 5, "Note de 1 à 5", 422)
                else:
                    v = round(min(now - events[0]["t"], 1800), 2)
        u["events"].append(dict(i=i, ref=e.ref, t=now, kind=e.kind, v=v))
        db.enregistrer(c, u)
    if e.kind == "click":
        entree = cache.get(e.uid)
        if entree is not None:
            # Ne garder que les entrées nécessaires au calcul.
            petit = {k: u[k] for k in ("uid", "history", "topics")}
            petit["refused"] = u.get("refused", [])
            background_tasks.add_task(preparer_liste, entree, petit)
    return result


@app.get("/admin/metrics", dependencies=[Depends(admin)])
def report():
    with db.pool.connection() as c:
        utilisateurs = db.profils(c)
        etat = db.etat(c)
    resultats = indicateurs(utilisateurs, etat, http=mesures_http())

    # Les paramètres affichés sont ceux réellement utilisés par le service.
    resultats["Détails techniques"]["Durée du cache (s)"] = CACHE_TTL_SECONDS
    resultats["Détails techniques"]["Préchauffage (s)"] = getattr(
        app.state, "intervalle_prechauffage", None
    )

    # Nombre de couples étudiant-fiche refusés, par cohorte.
    for groupe in ("Terrain", "TN", "TA"):
        if groupe in resultats:
            resultats[groupe]["Fiches refusées"] = sum(
                len(p.get("refused", []))
                for p in utilisateurs
                if groupe == "Terrain" or p["cohort"] == groupe
            )

    return resultats


@app.post("/admin/lambda", dependencies=[Depends(admin)])
def regler(lam: float):
    verifier(0 <= lam <= 1, "Lambda hors limites", 422)
    db.regler_lambda(lam)
    return {"lam": lam}


def conserver_duree_etl(debut_utc, fin_utc, resultat, duree):
    """Écrire la mesure dans la configuration existante, pour la bonne révision."""
    try:
        with db.pool.connection() as c:
            ecriture = c.execute("""
                UPDATE sie_state
                SET config = config || jsonb_build_object(
                    'mesure_etl', jsonb_build_object(
                        'rev', config->'rev',
                        'etl', config->'etl',
                        'duree_s', %s::double precision
                    )
                )
                WHERE id=1
                  AND (config->>'etl')::double precision BETWEEN %s AND %s
                  AND (config->>'samples')::integer = %s
                """, (duree, debut_utc, fin_utc, resultat["samples"]))
            conservee = ecriture.rowcount == 1
        if not conservee:
            logging.getLogger(__name__).warning(
                "Durée ETL non conservée : état du modèle modifié."
            )
        return conservee
    except Exception as exc:
        # L'ETL est déjà validé ; une mesure de monitoring ne doit pas l'annuler.
        logging.getLogger(__name__).warning(
            "Durée ETL non conservée (%s).", type(exc).__name__
        )
        return False


@app.post("/admin/etl", dependencies=[Depends(admin)])
def etl():
    # Sérialisation des cycles administrateur dans le processus FastAPI.
    with verrou_etl:
        debut_utc = time.time()
        debut = time.perf_counter()

        resultat = db.cycle_etl()

        duree = time.perf_counter() - debut
        fin_utc = time.time()
        resultat["duree_etl_s"] = round(duree, 2)
        resultat["duree_etl_conservee"] = conserver_duree_etl(
            debut_utc, fin_utc, resultat, resultat["duree_etl_s"]
        )
        print(f"Durée ETL : {duree:.2f} secondes", flush=True)

        if resultat["trained"]:
            prechauffer_sasrec()

        return resultat
