import hashlib
import os
import secrets
import time

from psycopg_pool import ConnectionPool
from psycopg.types.json import Jsonb
from moteur import root, items, N, entrainer


pool = ConnectionPool(
    os.environ["DATABASE_URL"],
    min_size=1,
    max_size=6,
    open=False
)

version = hashlib.sha256(
    (root / "catalogue.csv").read_bytes()
).hexdigest()


def initialiser():
    pool.open(wait=True)

    with pool.connection() as c:

        c.execute("""
            CREATE TABLE IF NOT EXISTS sie_users(
                uid TEXT PRIMARY KEY,
                secret TEXT,
                profile JSONB
            )
        """)

        c.execute("""
            CREATE TABLE IF NOT EXISTS sie_state(
                id INT PRIMARY KEY,
                config JSONB,
                weights BYTEA
            )
        """)

        c.execute("""
            CREATE TABLE IF NOT EXISTS sie_warehouse(
                uid TEXT PRIMARY KEY REFERENCES sie_users
                ON DELETE CASCADE,
                snapshot JSONB
            )
        """)

        config = dict(
            version=version,
            items=items,
            lam=1.0,
            pop=[0] * N,
            rev=0,
            etl=None,
            samples=0,
        )

        c.execute(
            "INSERT INTO sie_state VALUES(1,%s,NULL) "
            "ON CONFLICT DO NOTHING",
            (Jsonb(config),),
        )

        _adapter_catalogue(c)


def _adapter_catalogue(c):
    """Extension vérifiée de 20 à 50 fiches."""

    c.execute("SELECT id FROM sie_state WHERE id=1 FOR UPDATE")

    cfg = etat(c)

    if cfg["version"] == version:
        return

    ancien = cfg.get("items", [])

    if not (
        len(ancien) == 20
        and N == 50
        and items[:20] == ancien
        and len({r["id"] for r in items}) == N
    ):
        raise RuntimeError(
            "Migration refusée : vérifier le contenu "
            "et l'ordre des 20 fiches."
        )

    popularite = [0] * N

    for profil in profils(c):

        for i in profil["history"]:

            if type(i) is not int or not 0 <= i < len(ancien):
                raise RuntimeError(
                    "Migration refusée : indice historique invalide."
                )

            popularite[i] += 1

    # Réinitialiser les poids après extension du catalogue.
    changement = dict(
        version=version,
        items=items,
        pop=popularite,
        samples=0,
        etl=None,
        rev=time.time_ns(),
        version_precedente=cfg["version"],
    )

    publier(c, None, changement)

    print(
        "Catalogue 20 -> 50. Poids réinitialisés. "
        "Relancer le cycle ETL.",
        flush=True
    )


def etat(c):

    return c.execute(
        "SELECT config FROM sie_state WHERE id=1"
    ).fetchone()[0]


def profils(c):

    return [
        ligne[0]
        for ligne in c.execute(
            "SELECT profile FROM sie_users ORDER BY uid"
        )
    ]


def empreinte(cle):

    return hashlib.sha256(cle.encode()).hexdigest()


def inscrire(profil, cle):

    with pool.connection() as c:

        c.execute(
            "INSERT INTO sie_users VALUES(%s,%s,%s)",
            (
                profil["uid"],
                empreinte(cle),
                Jsonb(profil)
            ),
        )


def identifier(c, uid, cle):

    ligne = c.execute(
        "SELECT secret,profile FROM sie_users "
        "WHERE uid=%s FOR UPDATE",
        (uid,),
    ).fetchone()

    if ligne and secrets.compare_digest(
        ligne[0], empreinte(cle)
    ):
        return ligne[1]

    return None


def enregistrer(c, profil):

    profil["revision"] += 1

    c.execute(
        "UPDATE sie_users SET profile=%s WHERE uid=%s",
        (Jsonb(profil), profil["uid"])
    )


def regler_lambda(lam):

    with pool.connection() as c:

        c.execute(
            "UPDATE sie_state SET config=config || %s WHERE id=1",
            (Jsonb({"lam": lam}),),
        )


def publier(c, poids, info):

    c.execute(
        "UPDATE sie_state SET config=config || %s, "
        "weights=%s WHERE id=1",
        (Jsonb(info), poids),
    )


def supprimer(c, uid):

    # Invalider les poids ayant pu apprendre de ce profil.
    c.execute(
        "SELECT id FROM sie_state WHERE id=1 FOR UPDATE"
    )

    c.execute(
        "DELETE FROM sie_users WHERE uid=%s",
        (uid,)
    )

    publier(
        c,
        None,
        dict(
            rev=time.time_ns(),
            samples=0,
            pop=[0] * N,
            etl=None
        )
    )


def cycle_etl():
    """Extraire les traces, archiver et entraîner SASRec."""

    with pool.connection() as c:

        # Sérialiser le traitement avec les suppressions.
        c.execute(
            "SELECT id FROM sie_state WHERE id=1 FOR UPDATE"
        )

        utilisateurs = profils(c)

        popularite = [0] * N

        for profil in utilisateurs:

            # Popularité calculée sur les consultations.
            for i in profil["history"]:
                popularite[i] += 1

            # Extraction des traces.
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

            # NOUVEAU : archivage du feedback négatif.
            trace["refused"] = profil.get("refused", [])

            # Enregistrement dans l'entrepôt de données.
            c.execute(
                """
                INSERT INTO sie_warehouse VALUES(%s,%s)
                ON CONFLICT(uid)
                DO UPDATE SET snapshot=excluded.snapshot
                """,
                (profil["uid"], Jsonb(trace)),
            )

        # Entraînement SASRec sur les historiques positifs.
        poids, nombre = entrainer(utilisateurs)

        info = dict(
            etl=time.time(),
            samples=nombre,
            pop=popularite,
            rev=time.time_ns()
        )

        publier(c, poids, info)

        return {
            "samples": nombre,
            "trained": poids is not None
        }


def contexte(c, uid, cle):
    """Même verrou étudiant, sans transférer les anciens logs ni le catalogue."""
    ligne = c.execute("""
        SELECT u.secret, u.profile - 'logs',
               s.config->'rev', s.config->'lam', s.config->'pop'
        FROM sie_users u CROSS JOIN sie_state s
        WHERE u.uid=%s AND s.id=1
        FOR UPDATE OF u
    """, (uid,)).fetchone()
    if not ligne or not secrets.compare_digest(ligne[0], empreinte(cle)):
        return None, None
    return ligne[1], dict(rev=ligne[2], lam=ligne[3], pop=ligne[4])


def ajouter_log(c, uid, log):
    # Le profil partiel ne doit jamais remplacer le profil complet.
    return c.execute("""
        UPDATE sie_users SET profile = profile || jsonb_build_object(
            'logs', (profile->'logs') || %s::jsonb,
            'revision', (profile->>'revision')::bigint + 1
        ) WHERE uid=%s
        RETURNING jsonb_array_length(profile->'logs') - 1
    """, (Jsonb([log]), uid)).fetchone()[0]


def latence(uid, indice, ms, phases):
    # Conserver la même limite de mesure que dans le tableau de bord initial.
    with pool.connection() as c:
        c.execute("""
            UPDATE sie_users SET profile=jsonb_set(
                profile, ARRAY['logs', %s::text],
                (profile->'logs'->%s::int) || %s::jsonb
            ) WHERE uid=%s
        """, (str(indice), indice, Jsonb(dict(ms=ms, phases=phases)), uid))
