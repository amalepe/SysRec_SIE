"""PostgreSQL. Un document par étudiant pour ce pilote de petite taille."""

import hashlib
import os
import secrets
import time
from psycopg_pool import ConnectionPool
from psycopg.types.json import Jsonb
from moteur import root, items, N, entrainer

pool = ConnectionPool(os.environ["DATABASE_URL"], min_size=1, max_size=6, open=False)
version = hashlib.sha256((root / "catalogue.csv").read_bytes()).hexdigest()


def initialiser():
    pool.open(wait=True)
    with pool.connection() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS sie_users(
            uid TEXT PRIMARY KEY, secret TEXT, profile JSONB)""")
        c.execute("""CREATE TABLE IF NOT EXISTS sie_state(
            id INT PRIMARY KEY, config JSONB, weights BYTEA)""")
        c.execute("""CREATE TABLE IF NOT EXISTS sie_warehouse(
            uid TEXT PRIMARY KEY REFERENCES sie_users ON DELETE CASCADE,
            snapshot JSONB)""")
        config = dict(
            version=version,
            items=items,
            lam=1.0,  # Valeur initiale retenue sur OULAD
            pop=[0] * N,
            rev=0,
            etl=None,
            samples=0,
        )
        c.execute(
            "INSERT INTO sie_state VALUES(1,%s,NULL) ON CONFLICT DO NOTHING",
            (Jsonb(config),),
        )
        if etat(c)["version"] != version:
            raise RuntimeError(
                "Le catalogue a changé. Vérifier le mapping avant migration."
            )


def etat(c):
    return c.execute("SELECT config FROM sie_state WHERE id=1").fetchone()[0]


def profils(c):
    return [
        ligne[0] for ligne in c.execute("SELECT profile FROM sie_users ORDER BY uid")
    ]


def empreinte(cle):
    return hashlib.sha256(cle.encode()).hexdigest()


def inscrire(profil, cle):
    with pool.connection() as c:
        c.execute(
            "INSERT INTO sie_users VALUES(%s,%s,%s)",
            (profil["uid"], empreinte(cle), Jsonb(profil)),
        )


def identifier(c, uid, cle):
    ligne = c.execute(
        "SELECT secret,profile FROM sie_users WHERE uid=%s FOR UPDATE", (uid,)
    ).fetchone()
    if ligne and secrets.compare_digest(ligne[0], empreinte(cle)):
        return ligne[1]
    return None


def enregistrer(c, profil):
    profil["revision"] += 1
    c.execute(
        "UPDATE sie_users SET profile=%s WHERE uid=%s", (Jsonb(profil), profil["uid"])
    )


def regler_lambda(lam):
    with pool.connection() as c:
        c.execute(
            "UPDATE sie_state SET config=config || %s WHERE id=1",
            (Jsonb({"lam": lam}),),
        )


def publier(c, poids, info):
    c.execute(
        "UPDATE sie_state SET config=config || %s, weights=%s WHERE id=1",
        (Jsonb(info), poids),
    )


def supprimer(c, uid):
    # Invalider les poids qui ont pu apprendre de ce profil.
    c.execute("SELECT id FROM sie_state WHERE id=1 FOR UPDATE")
    c.execute("DELETE FROM sie_users WHERE uid=%s", (uid,))
    publier(c, None, dict(rev=time.time_ns(), samples=0, pop=[0] * N, etl=None))


def cycle_etl():
    """Extraire les traces, compter les ouvertures, archiver et publier."""
    with pool.connection() as c:
        # Sérialiser ce traitement avec les suppressions.
        c.execute("SELECT id FROM sie_state WHERE id=1 FOR UPDATE")
        utilisateurs = profils(c)
        popularite = [0] * N
        for profil in utilisateurs:
            for i in profil["history"]:
                popularite[i] += 1
            trace = {
                k: profil[k]
                for k in [
                    "events",
                    "history",
                    "cohort",
                    "revision",
                    "version",
                    "logs",
                    "arm",
                ]
            }
            c.execute(
                """INSERT INTO sie_warehouse VALUES(%s,%s)
                         ON CONFLICT(uid) DO UPDATE SET snapshot=excluded.snapshot""",
                (profil["uid"], Jsonb(trace)),
            )

        poids, nombre = entrainer(utilisateurs)
        info = dict(etl=time.time(), samples=nombre, pop=popularite, rev=time.time_ns())
        publier(c, poids, info)
        return {"samples": nombre, "trained": poids is not None}


def latence(uid, indice, ms):
    # Ajouter la durée après validation de la transaction principale.
    with pool.connection() as c:
        c.execute(
            """UPDATE sie_users SET profile=jsonb_set(
            profile, ARRAY['logs',%s,'ms'], to_jsonb(%s::float)) WHERE uid=%s""",
            (str(indice), ms, uid),
        )
