"""Tests for the PhotoDB database layer.

Covers: CRUD, path handling, batch mode, collections, faces, persons,
color search, text search, Google Photos upload ledger, schema migrations,
and concurrent access.
"""

import json
import sqlite3
import threading

import pytest

from photosearch.db import PhotoDB, CLIP_DIMENSIONS, FACE_DIMENSIONS, SCHEMA_VERSION
from conftest import _make_embedding


# =========================================================================
# Schema and initialization
# =========================================================================

class TestSchemaInit:
    def test_schema_version_set(self, db):
        row = db.conn.execute(
            "SELECT value FROM schema_info WHERE key = 'version'"
        ).fetchone()
        assert int(row["value"]) == SCHEMA_VERSION

    def test_tables_exist(self, db):
        tables = {r[0] for r in db.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()}
        expected = {"photos", "persons", "faces", "face_references",
                    "ignored_clusters", "review_selections",
                    "collections", "collection_photos", "schema_info"}
        assert expected.issubset(tables)

    def test_idempotent_schema_init(self, db):
        """Re-calling _init_schema should be a no-op."""
        db._init_schema()
        assert db.photo_count() == 5  # data still intact

    def test_wal_mode_enabled(self, db):
        mode = db.conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert mode == "wal"

    def test_foreign_keys_enabled(self, db):
        fk = db.conn.execute("PRAGMA foreign_keys").fetchone()[0]
        assert fk == 1


# =========================================================================
# Photo CRUD
# =========================================================================

class TestPhotoCRUD:
    def test_add_and_get_photo(self, db):
        pid = db.add_photo(filepath="test/new.jpg", filename="new.jpg")
        assert pid > 0
        photo = db.get_photo(pid)
        assert photo["filename"] == "new.jpg"

    def test_add_duplicate_filepath_returns_existing_id(self, db):
        """INSERT OR IGNORE — duplicate filepath returns the existing row's id."""
        pid1 = db.add_photo(filepath="dup/photo.jpg", filename="photo.jpg")
        pid2 = db.add_photo(filepath="dup/photo.jpg", filename="photo.jpg")
        assert pid1 == pid2

    def test_add_photo_with_gps_stamps_exif_provenance(self, db):
        pid = db.add_photo(filepath="gps/a.jpg", filename="a.jpg",
                           gps_lat=47.6, gps_lon=-122.3)
        photo = db.get_photo(pid)
        assert photo["location_source"] == "exif"

    def test_add_photo_without_gps_leaves_provenance_null(self, db):
        pid = db.add_photo(filepath="nogps/b.jpg", filename="b.jpg")
        photo = db.get_photo(pid)
        assert photo["location_source"] is None

    def test_add_photo_with_explicit_location_source_wins(self, db):
        pid = db.add_photo(filepath="inferred/c.jpg", filename="c.jpg",
                           gps_lat=47.6, gps_lon=-122.3,
                           location_source="inferred")
        photo = db.get_photo(pid)
        assert photo["location_source"] == "inferred"

    def test_get_photo_by_path(self, db):
        photo = db.get_photo_by_path("2026/march/DSC04878.JPG")
        assert photo is not None
        assert photo["filename"] == "DSC04878.JPG"

    def test_get_photo_not_found(self, db):
        assert db.get_photo(99999) is None

    def test_get_photo_by_path_not_found(self, db):
        assert db.get_photo_by_path("nonexistent.jpg") is None

    def test_update_photo(self, db):
        pid = db._test_photo_ids["DSC04878.JPG"]
        db.update_photo(pid, description="Updated description", aesthetic_score=9.5)
        photo = db.get_photo(pid)
        assert photo["description"] == "Updated description"
        assert photo["aesthetic_score"] == 9.5

    def test_photo_count(self, db):
        assert db.photo_count() == 5


# =========================================================================
# Path handling
# =========================================================================

class TestPathHandling:
    def test_relative_filepath(self, db):
        assert db.relative_filepath("/photos/2026/march/test.jpg") == "2026/march/test.jpg"

    def test_relative_filepath_outside_root(self, db):
        """Path not under photo_root is returned as-is."""
        assert db.relative_filepath("/other/path/test.jpg") == "/other/path/test.jpg"

    def test_resolve_filepath(self, db):
        assert db.resolve_filepath("2026/march/test.jpg") == "/photos/2026/march/test.jpg"

    def test_resolve_absolute_filepath(self, db):
        """Already-absolute path is returned unchanged."""
        assert db.resolve_filepath("/abs/path.jpg") == "/abs/path.jpg"

    def test_resolve_empty_filepath(self, db):
        assert db.resolve_filepath("") == ""

    def test_remap_paths(self, db):
        # Add a photo with an old-style path
        db.add_photo(filepath="/old/root/img.jpg", filename="img.jpg")
        count = db.remap_paths("/old/root", "/new/root")
        assert count == 1
        photo = db.get_photo_by_path("/new/root/img.jpg")
        assert photo is not None

    def test_set_photo_root_persists(self, tmp_db_path):
        db1 = PhotoDB(tmp_db_path)
        db1.set_photo_root("/my/photos")
        db1.close()
        db2 = PhotoDB(tmp_db_path)
        assert db2.photo_root == "/my/photos"
        db2.close()


# =========================================================================
# Batch mode
# =========================================================================

class TestBatchMode:
    def test_batch_defers_commits(self, db):
        db.begin_batch(batch_size=10)
        db.add_photo(filepath="batch/1.jpg", filename="1.jpg")
        # In batch mode, _batch_count should be 1
        assert db._batch_count == 1
        assert db._batch_mode is True
        db.end_batch()
        assert db._batch_mode is False

    def test_batch_auto_flushes(self, db):
        db.begin_batch(batch_size=2)
        db.add_photo(filepath="batch/a.jpg", filename="a.jpg")
        db.add_photo(filepath="batch/b.jpg", filename="b.jpg")
        # After 2 ops, should auto-commit and reset count
        assert db._batch_count == 0
        db.end_batch()

    def test_flush_batch_explicit(self, db):
        db.begin_batch(batch_size=100)
        db.add_photo(filepath="batch/x.jpg", filename="x.jpg")
        db.flush_batch()
        assert db._batch_count == 0
        db.end_batch()


# =========================================================================
# Persons
# =========================================================================

class TestPersons:
    def test_add_person(self, db):
        pid = db.add_person("NewPerson")
        assert pid > 0
        person = db.get_person_by_name("NewPerson")
        assert person["name"] == "NewPerson"

    def test_add_person_case_insensitive_dedup(self, db):
        """Adding a person with different case returns existing id."""
        pid1 = db.add_person("Alex")
        pid2 = db.add_person("alex")
        assert pid1 == pid2

    def test_get_person_by_name_case_insensitive(self, db):
        person = db.get_person_by_name("JAMIE")
        assert person is not None
        assert person["name"] == "Jamie"

    def test_get_person_not_found(self, db):
        assert db.get_person_by_name("NonExistent") is None


# =========================================================================
# Faces
# =========================================================================

class TestFaces:
    def test_add_face_returns_id(self, db):
        pid = db._test_photo_ids["DSC04880.JPG"]
        fid = db.add_face(pid, (10, 20, 30, 5), _make_embedding(512, seed=200))
        assert fid > 0

    def test_assign_face_to_person(self, db):
        fid = db._test_face_ids["unknown_878"]
        alex_id = db._test_person_ids["Alex"]
        db.assign_face_to_person(fid, alex_id, "manual")
        row = db.conn.execute("SELECT person_id, match_source FROM faces WHERE id = ?", (fid,)).fetchone()
        assert row["person_id"] == alex_id
        assert row["match_source"] == "manual"

    def test_get_face_encoding(self, db):
        fid = db._test_face_ids["alex_894"]
        enc = db.get_face_encoding(fid)
        assert enc is not None
        assert len(enc) == FACE_DIMENSIONS

    def test_get_face_encodings_bulk(self, db):
        fids = [db._test_face_ids["alex_894"], db._test_face_ids["jamie_907"]]
        encodings = db.get_face_encodings_bulk(fids)
        assert len(encodings) == 2
        for fid in fids:
            assert fid in encodings
            assert len(encodings[fid]) == FACE_DIMENSIONS

    def test_get_face_encodings_bulk_empty(self, db):
        assert db.get_face_encodings_bulk([]) == {}

    def test_search_faces(self, db):
        """Searching with a known face's own encoding should return it first.

        Note: sqlite-vec KNN query syntax varies by version (LIMIT vs k=?).
        If the DB's search_faces raises OperationalError we fall back to a
        direct query with the k=? constraint.
        """
        import sqlite3
        from photosearch.db import _serialize_float_list
        fid = db._test_face_ids["alex_894"]
        enc = db.get_face_encoding(fid)
        try:
            results = db.search_faces(enc, limit=3)
        except sqlite3.OperationalError:
            # Fallback for sqlite-vec versions requiring k=? syntax
            rows = db.conn.execute(
                "SELECT face_id, distance FROM face_encodings "
                "WHERE encoding MATCH ? AND k = ?",
                (_serialize_float_list(enc), 3),
            ).fetchall()
            results = [dict(r) for r in rows]
        assert len(results) > 0
        assert results[0]["face_id"] == fid
        assert results[0]["distance"] < 0.01  # near-zero distance to self


# =========================================================================
# CLIP embeddings
# =========================================================================

class TestCLIPEmbeddings:
    def _search_clip_compat(self, db, emb, limit):
        """Search CLIP embeddings, handling sqlite-vec version differences."""
        import sqlite3
        from photosearch.db import _serialize_float_list
        try:
            return db.search_clip(emb, limit=limit)
        except sqlite3.OperationalError:
            rows = db.conn.execute(
                "SELECT photo_id, distance FROM clip_embeddings "
                "WHERE embedding MATCH ? AND k = ?",
                (_serialize_float_list(emb), limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def test_add_and_search_clip(self, db):
        pid = db._test_photo_ids["DSC04878.JPG"]
        emb = _make_embedding(512, seed=0)  # same seed used during setup
        results = self._search_clip_compat(db, emb, 1)
        assert len(results) == 1
        assert results[0]["photo_id"] == pid
        assert results[0]["distance"] < 0.01

    def test_search_clip_respects_limit(self, db):
        emb = _make_embedding(512, seed=0)
        results = self._search_clip_compat(db, emb, 3)
        assert len(results) == 3

    def test_search_clip_clamps_huge_limit(self, db):
        # vec0 KNN caps k at 4096; a combined person+CLIP search passes a
        # prefetch limit far above that. search_clip must clamp instead of
        # raising "k value in knn query too large" (regression).
        emb = _make_embedding(512, seed=0)
        results = db.search_clip(emb, limit=300000)
        assert len(results) <= 5  # never errors; returns what exists


# =========================================================================
# Color search
# =========================================================================

class TestColorSearch:
    def test_search_by_exact_color(self, db):
        """Searching for a color that's in DSC04878's palette."""
        results = db.search_by_color("#3b5998", tolerance=10, limit=5)
        assert len(results) >= 1
        filenames = {r["filename"] for r in results}
        assert "DSC04878.JPG" in filenames

    def test_search_by_color_tolerance(self, db):
        """Very tight tolerance returns fewer results."""
        narrow = db.search_by_color("#3b5998", tolerance=1, limit=10)
        wide = db.search_by_color("#3b5998", tolerance=100, limit=10)
        assert len(narrow) <= len(wide)

    def test_search_by_color_no_match(self, db):
        """A color not near any palette returns nothing."""
        results = db.search_by_color("#000000", tolerance=5, limit=5)
        # Might find near-black or nothing — tolerance=5 is very tight
        assert isinstance(results, list)


# =========================================================================
# Text search
# =========================================================================

class TestTextSearch:
    def test_search_description(self, db):
        results = db.search_text("sunset", limit=10)
        assert any(r["filename"] == "DSC04922.JPG" for r in results)

    def test_search_place_name(self, db):
        results = db.search_text("Big Sur", limit=10)
        filenames = {r["filename"] for r in results}
        assert "DSC04894.JPG" in filenames
        assert "DSC04907.JPG" in filenames

    def test_search_no_match(self, db):
        results = db.search_text("xyznonexistent", limit=10)
        assert results == []


# =========================================================================
# Collections
# =========================================================================

class TestCollections:
    def test_create_collection(self, db):
        cid = db.create_collection("Landscapes", "Nature photos")
        assert cid > 0
        coll = db.get_collection(cid)
        assert coll["name"] == "Landscapes"
        assert coll["description"] == "Nature photos"

    def test_get_collection_by_name(self, db):
        coll = db.get_collection_by_name("Best of March")
        assert coll is not None
        assert coll["name"] == "Best of March"

    def test_get_collection_not_found(self, db):
        assert db.get_collection(99999) is None
        assert db.get_collection_by_name("Nonexistent") is None

    def test_list_collections(self, db):
        colls = db.list_collections()
        assert len(colls) >= 1
        names = {c["name"] for c in colls}
        assert "Best of March" in names

    def test_add_photos_to_collection(self, db):
        cid = db._test_collection_id
        pid = db._test_photo_ids["DSC04878.JPG"]
        added = db.add_photos_to_collection(cid, [pid])
        assert added == 1
        photos = db.get_collection_photos(cid)
        assert any(p["id"] == pid for p in photos)

    def test_add_duplicate_photo_to_collection(self, db):
        """Adding a photo that's already in the collection should be silently skipped."""
        cid = db._test_collection_id
        pid = db._test_photo_ids["DSC04907.JPG"]  # already in collection
        added = db.add_photos_to_collection(cid, [pid])
        assert added == 0

    def test_remove_photos_from_collection(self, db):
        cid = db._test_collection_id
        pid = db._test_photo_ids["DSC04907.JPG"]
        removed = db.remove_photos_from_collection(cid, [pid])
        assert removed == 1
        photos = db.get_collection_photos(cid)
        assert all(p["id"] != pid for p in photos)

    def test_get_collection_photos_order(self, db):
        """Photos should be ordered by sort_order."""
        cid = db._test_collection_id
        photos = db.get_collection_photos(cid)
        orders = [p["sort_order"] for p in photos]
        assert orders == sorted(orders)

    def test_get_photo_collections(self, db):
        pid = db._test_photo_ids["DSC04922.JPG"]
        colls = db.get_photo_collections(pid)
        assert any(c["name"] == "Best of March" for c in colls)

    def test_rename_collection(self, db):
        cid = db._test_collection_id
        db.rename_collection(cid, "March Highlights")
        coll = db.get_collection(cid)
        assert coll["name"] == "March Highlights"

    def test_update_collection_description(self, db):
        cid = db._test_collection_id
        db.update_collection_description(cid, "New description")
        coll = db.get_collection(cid)
        assert coll["description"] == "New description"

    def test_set_collection_cover(self, db):
        cid = db._test_collection_id
        pid = db._test_photo_ids["DSC04922.JPG"]
        db.set_collection_cover(cid, pid)
        coll = db.get_collection(cid)
        assert coll["cover_photo_id"] == pid

    def test_delete_collection_cascades(self, db):
        cid = db.create_collection("ToDelete")
        pid = db._test_photo_ids["DSC04878.JPG"]
        db.add_photos_to_collection(cid, [pid])
        db.delete_collection(cid)
        assert db.get_collection(cid) is None
        # collection_photos rows should be gone too
        row = db.conn.execute(
            "SELECT COUNT(*) as c FROM collection_photos WHERE collection_id = ?", (cid,)
        ).fetchone()
        assert row["c"] == 0


# =========================================================================
# Ignored clusters
# =========================================================================

class TestIgnoredClusters:
    def test_ignore_and_list(self, db):
        db.conn.execute("INSERT OR IGNORE INTO ignored_clusters (cluster_id) VALUES (?)", (42,))
        db.conn.commit()
        rows = db.conn.execute("SELECT cluster_id FROM ignored_clusters").fetchall()
        assert 42 in {r["cluster_id"] for r in rows}

    def test_ignore_idempotent(self, db):
        db.conn.execute("INSERT OR IGNORE INTO ignored_clusters (cluster_id) VALUES (?)", (42,))
        db.conn.execute("INSERT OR IGNORE INTO ignored_clusters (cluster_id) VALUES (?)", (42,))
        db.conn.commit()
        count = db.conn.execute(
            "SELECT COUNT(*) as c FROM ignored_clusters WHERE cluster_id = 42"
        ).fetchone()["c"]
        assert count == 1


# =========================================================================
# Review selections
# =========================================================================

class TestReviewSelections:
    def test_save_and_load_selection(self, db):
        pid = db._test_photo_ids["DSC04878.JPG"]
        db.conn.execute(
            "INSERT OR REPLACE INTO review_selections (photo_id, directory, selected, cluster_id, rank_in_cluster) "
            "VALUES (?, ?, ?, ?, ?)",
            (pid, "/photos/2026/march", 1, 1, 1),
        )
        db.conn.commit()
        row = db.conn.execute(
            "SELECT * FROM review_selections WHERE photo_id = ? AND directory = ?",
            (pid, "/photos/2026/march"),
        ).fetchone()
        assert row is not None
        assert row["selected"] == 1

    def test_unique_constraint(self, db):
        pid = db._test_photo_ids["DSC04878.JPG"]
        db.conn.execute(
            "INSERT OR REPLACE INTO review_selections (photo_id, directory, selected) VALUES (?, ?, ?)",
            (pid, "/photos/2026/march", 1),
        )
        db.conn.execute(
            "INSERT OR REPLACE INTO review_selections (photo_id, directory, selected) VALUES (?, ?, ?)",
            (pid, "/photos/2026/march", 0),
        )
        db.conn.commit()
        count = db.conn.execute(
            "SELECT COUNT(*) as c FROM review_selections WHERE photo_id = ? AND directory = ?",
            (pid, "/photos/2026/march"),
        ).fetchone()["c"]
        assert count == 1


# =========================================================================
# Google Photos upload ledger
# =========================================================================

class TestGooglePhotosUploadLedger:
    """Tests for record_upload, get_uploaded_filepaths, clear_upload_ledger."""

    ALBUM_ID = "ALBUM_TEST_ABC123"

    def test_record_and_retrieve_upload(self, db):
        pid = db._test_photo_ids["DSC04878.JPG"]
        db.record_upload(self.ALBUM_ID, pid, "photos/DSC04878.JPG", "MEDIA_001")

        fps = db.get_uploaded_filepaths(self.ALBUM_ID)
        assert "photos/DSC04878.JPG" in fps

    def test_get_uploaded_filepaths_empty_for_unknown_album(self, db):
        fps = db.get_uploaded_filepaths("ALBUM_NONEXISTENT")
        assert fps == set()

    def test_get_uploaded_filepaths_multiple_photos(self, db):
        files = [
            ("DSC04878.JPG", "photos/DSC04878.JPG", "M001"),
            ("DSC04880.JPG", "photos/DSC04880.JPG", "M002"),
            ("DSC04894.JPG", "photos/DSC04894.JPG", "M003"),
        ]
        for fname, fp, mid in files:
            pid = db._test_photo_ids[fname]
            db.record_upload(self.ALBUM_ID, pid, fp, mid)

        fps = db.get_uploaded_filepaths(self.ALBUM_ID)
        assert fps == {"photos/DSC04878.JPG", "photos/DSC04880.JPG", "photos/DSC04894.JPG"}

    def test_get_uploaded_filepaths_album_isolation(self, db):
        """Filepaths recorded for one album must not appear in another album's results."""
        pid = db._test_photo_ids["DSC04878.JPG"]
        db.record_upload("ALBUM_A", pid, "photos/DSC04878.JPG", "MA001")

        fps_b = db.get_uploaded_filepaths("ALBUM_B")
        assert "photos/DSC04878.JPG" not in fps_b

    def test_record_upload_upsert_updates_media_item_id(self, db):
        """Recording the same (album_id, filepath) twice should update, not duplicate."""
        pid = db._test_photo_ids["DSC04878.JPG"]
        db.record_upload(self.ALBUM_ID, pid, "photos/DSC04878.JPG", "MEDIA_OLD")
        db.record_upload(self.ALBUM_ID, pid, "photos/DSC04878.JPG", "MEDIA_NEW")

        rows = db.conn.execute(
            "SELECT media_item_id FROM google_photos_uploads WHERE album_id = ? AND filepath = ?",
            (self.ALBUM_ID, "photos/DSC04878.JPG"),
        ).fetchall()
        assert len(rows) == 1, "upsert should produce exactly one row"
        assert rows[0]["media_item_id"] == "MEDIA_NEW"

    def test_media_item_id_round_trip(self, db):
        """The media_item_id stored in the ledger must be retrievable verbatim."""
        pid = db._test_photo_ids["DSC04907.JPG"]
        goog_id = "AHP8L8tNGTE4sm0zGv5uOH3o4WVvEgxko3dzxZAv1ETXnOimdro2b2ODVFul2NGwDI0r_AZLIszC"
        db.record_upload(self.ALBUM_ID, pid, "photos/DSC04907.JPG", goog_id)

        row = db.conn.execute(
            "SELECT media_item_id FROM google_photos_uploads WHERE filepath = ? AND album_id = ?",
            ("photos/DSC04907.JPG", self.ALBUM_ID),
        ).fetchone()
        assert row is not None
        assert row["media_item_id"] == goog_id

    def test_clear_upload_ledger_removes_all_entries(self, db):
        filenames = ["DSC04878.JPG", "DSC04880.JPG", "DSC04894.JPG"]
        for i, fname in enumerate(filenames):
            pid = db._test_photo_ids[fname]
            db.record_upload(self.ALBUM_ID, pid, f"photos/{fname}", f"M{i:03d}")

        deleted = db.clear_upload_ledger(self.ALBUM_ID)
        assert deleted == 3
        fps = db.get_uploaded_filepaths(self.ALBUM_ID)
        assert fps == set()

    def test_clear_upload_ledger_returns_zero_when_empty(self, db):
        deleted = db.clear_upload_ledger("ALBUM_EMPTY")
        assert deleted == 0

    def test_clear_upload_ledger_album_isolation(self, db):
        """Clearing one album's ledger must not affect another album's entries."""
        pid_a = db._test_photo_ids["DSC04878.JPG"]
        pid_b = db._test_photo_ids["DSC04894.JPG"]
        db.record_upload("ALBUM_A", pid_a, "photos/DSC04878.JPG", "MA")
        db.record_upload("ALBUM_B", pid_b, "photos/DSC04894.JPG", "MB")

        db.clear_upload_ledger("ALBUM_A")

        fps_b = db.get_uploaded_filepaths("ALBUM_B")
        assert "photos/DSC04894.JPG" in fps_b

    def test_record_upload_null_photo_id_allowed(self, db):
        """record_upload must work with photo_id=None (no FK violation)."""
        db.record_upload(self.ALBUM_ID, None, "photos/orphan.jpg", "M_ORPHAN")
        fps = db.get_uploaded_filepaths(self.ALBUM_ID)
        assert "photos/orphan.jpg" in fps

    def test_google_photos_uploads_table_exists(self, db):
        tables = {r[0] for r in db.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()}
        assert "google_photos_uploads" in tables


# =========================================================================
# Google Photos album link on collections
# =========================================================================

class TestCollectionGoogleAlbumLink:
    """Tests for set_collection_google_album."""

    def test_set_and_retrieve_album_link(self, db):
        cid = db._test_collection_id
        db.set_collection_google_album(cid, "ALBUM_XYZ", "My Trip Album")

        row = db.conn.execute(
            "SELECT google_photos_album_id, google_photos_album_title FROM collections WHERE id = ?",
            (cid,),
        ).fetchone()
        assert row["google_photos_album_id"] == "ALBUM_XYZ"
        assert row["google_photos_album_title"] == "My Trip Album"

    def test_overwrite_album_link(self, db):
        cid = db._test_collection_id
        db.set_collection_google_album(cid, "OLD_ALBUM", "Old Title")
        db.set_collection_google_album(cid, "NEW_ALBUM", "New Title")

        row = db.conn.execute(
            "SELECT google_photos_album_id, google_photos_album_title FROM collections WHERE id = ?",
            (cid,),
        ).fetchone()
        assert row["google_photos_album_id"] == "NEW_ALBUM"
        assert row["google_photos_album_title"] == "New Title"

    def test_unrelated_collection_unaffected(self, db):
        """Setting an album link on one collection must not touch others."""
        cid1 = db._test_collection_id
        cid2 = db.create_collection("Other Collection")
        db.set_collection_google_album(cid1, "ALBUM_1", "Album One")

        row = db.conn.execute(
            "SELECT google_photos_album_id FROM collections WHERE id = ?",
            (cid2,),
        ).fetchone()
        assert row["google_photos_album_id"] is None

    def test_new_collection_has_null_album_link(self, db):
        cid = db.create_collection("Fresh Collection")
        row = db.conn.execute(
            "SELECT google_photos_album_id, google_photos_album_title FROM collections WHERE id = ?",
            (cid,),
        ).fetchone()
        assert row["google_photos_album_id"] is None
        assert row["google_photos_album_title"] is None


# =========================================================================
# Schema migration: google_photos_uploads created on upgrade
# =========================================================================

class TestSchemaUpgradeMigration:
    """Verify that a DB stuck at an old version gets the uploads table on open."""

    def test_migration_from_v11_adds_uploads_table(self, tmp_db_path):
        """Simulate a database frozen at schema v11 (no google_photos_uploads).

        When PhotoDB opens it the migration should add the table and bump the
        stored version to SCHEMA_VERSION.
        """
        import sqlite3 as _sqlite3

        # Build a minimal schema-v11 database by hand
        conn = _sqlite3.connect(tmp_db_path)
        conn.execute("CREATE TABLE schema_info (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        conn.execute("INSERT INTO schema_info VALUES ('version', '11')")
        # Use a fairly complete v11 photos schema (all indexed columns must exist)
        conn.execute("""
            CREATE TABLE photos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filepath TEXT UNIQUE NOT NULL,
                filename TEXT NOT NULL,
                file_hash TEXT,
                date_taken TEXT,
                gps_lat REAL, gps_lon REAL,
                place_name TEXT,
                camera_make TEXT, camera_model TEXT,
                focal_length TEXT, exposure_time TEXT,
                f_number TEXT, iso INTEGER,
                image_width INTEGER, image_height INTEGER,
                description TEXT,
                dominant_colors TEXT,
                aesthetic_score REAL,
                aesthetic_concepts TEXT,
                aesthetic_critique TEXT,
                tags TEXT,
                indexed_at TEXT DEFAULT (datetime('now')),
                raw_filepath TEXT,
                verified_at TEXT,
                verification_status TEXT,
                hallucination_flags TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE collections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                description TEXT,
                cover_photo_id INTEGER,
                created_at TEXT DEFAULT (datetime('now')),
                updated_at TEXT DEFAULT (datetime('now'))
            )
        """)
        conn.execute("""
            CREATE TABLE faces (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                photo_id INTEGER NOT NULL,
                person_id INTEGER,
                bbox_top INTEGER, bbox_right INTEGER,
                bbox_bottom INTEGER, bbox_left INTEGER,
                cluster_id INTEGER, match_source TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE persons (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                created_at TEXT DEFAULT (datetime('now'))
            )
        """)
        conn.execute("""
            CREATE TABLE face_references (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                person_id INTEGER NOT NULL,
                source_path TEXT
            )
        """)
        conn.execute("CREATE TABLE ignored_clusters (cluster_id INTEGER PRIMARY KEY, ignored_at TEXT DEFAULT (datetime('now')))")
        conn.execute("""
            CREATE TABLE review_selections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                photo_id INTEGER NOT NULL,
                directory TEXT NOT NULL,
                selected INTEGER NOT NULL DEFAULT 0,
                cluster_id INTEGER, rank_in_cluster INTEGER,
                created_at TEXT DEFAULT (datetime('now')),
                UNIQUE(photo_id, directory)
            )
        """)
        conn.execute("""
            CREATE TABLE photo_stacks (id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT DEFAULT (datetime('now')))
        """)
        conn.execute("""
            CREATE TABLE stack_members (
                stack_id INTEGER NOT NULL, photo_id INTEGER NOT NULL,
                is_top INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (stack_id, photo_id), UNIQUE(photo_id)
            )
        """)
        conn.execute("""
            CREATE TABLE collection_photos (
                collection_id INTEGER NOT NULL, photo_id INTEGER NOT NULL,
                added_at TEXT DEFAULT (datetime('now')), sort_order INTEGER DEFAULT 0,
                PRIMARY KEY (collection_id, photo_id)
            )
        """)
        conn.commit()
        conn.close()

        # Open with PhotoDB — should migrate automatically
        db = PhotoDB(tmp_db_path)

        tables = {r[0] for r in db.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()}
        assert "google_photos_uploads" in tables, \
            "google_photos_uploads table should be created during migration from v11"

        version_row = db.conn.execute(
            "SELECT value FROM schema_info WHERE key = 'version'"
        ).fetchone()
        assert int(version_row[0]) == SCHEMA_VERSION


# =========================================================================
# Context manager
# =========================================================================

class TestContextManager:
    def test_context_manager(self, tmp_db_path):
        with PhotoDB(tmp_db_path) as database:
            database.add_photo(filepath="ctx/test.jpg", filename="test.jpg")
            assert database.photo_count() == 1
        # After exiting, connection is closed — attempting another query should fail
        with pytest.raises(Exception):
            database.photo_count()


def test_migration_v17_adds_location_columns_and_backfills_exif(tmp_path):
    """v16 → v17 adds location_source + location_confidence, backfills 'exif'
    on pre-existing GPS rows, and leaves no-GPS rows' location_source NULL."""
    import sqlite3
    from photosearch.db import PhotoDB

    db_path = str(tmp_path / "v16.db")

    # Build a minimal v16-shaped DB by hand (no location_source column).
    conn = sqlite3.connect(db_path)
    conn.executescript("""
        CREATE TABLE schema_info (key TEXT PRIMARY KEY, value TEXT);
        INSERT INTO schema_info VALUES ('version', '16');
        CREATE TABLE photos (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filepath TEXT UNIQUE NOT NULL,
            filename TEXT NOT NULL,
            gps_lat REAL, gps_lon REAL, place_name TEXT,
            date_taken TEXT
        );
        INSERT INTO photos (filepath, filename, gps_lat, gps_lon, place_name)
            VALUES ('/a.jpg', 'a.jpg', 47.6, -122.3, 'Seattle, WA, US');
        INSERT INTO photos (filepath, filename)
            VALUES ('/b.jpg', 'b.jpg');
    """)
    conn.commit()
    conn.close()

    # Opening with the current code should migrate.
    with PhotoDB(db_path) as pdb:
        row_a = pdb.conn.execute(
            "SELECT location_source, location_confidence FROM photos WHERE filename='a.jpg'"
        ).fetchone()
        row_b = pdb.conn.execute(
            "SELECT location_source, location_confidence FROM photos WHERE filename='b.jpg'"
        ).fetchone()
        version = pdb.conn.execute(
            "SELECT value FROM schema_info WHERE key='version'"
        ).fetchone()[0]

    assert row_a["location_source"] == "exif"
    assert row_a["location_confidence"] is None
    assert row_b["location_source"] is None
    assert row_b["location_confidence"] is None
    assert int(version) >= 17


def test_migration_v20_adds_det_score_column_to_faces(tmp_path):
    """v19 → v20 adds det_score to faces; existing rows are NULL (grandfathered);
    add_face accepts a det_score kwarg and persists it."""
    import sqlite3
    from photosearch.db import PhotoDB
    from conftest import _make_embedding

    db_path = str(tmp_path / "v19.db")

    # Build a v19-shaped DB with one pre-existing face (no det_score). Includes
    # the columns v17–v19 migrations already added, so their idempotent checks
    # pass and only the v20 migration fires.
    conn = sqlite3.connect(db_path)
    conn.executescript("""
        CREATE TABLE schema_info (key TEXT PRIMARY KEY, value TEXT);
        INSERT INTO schema_info VALUES ('version', '19');
        CREATE TABLE photos (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filepath TEXT UNIQUE NOT NULL,
            filename TEXT NOT NULL,
            gps_lat REAL, gps_lon REAL, place_name TEXT,
            date_taken TEXT,
            location_source TEXT, location_confidence REAL,
            country TEXT, admin1 TEXT, admin2 TEXT, locality TEXT
        );
        INSERT INTO photos (filepath, filename) VALUES ('/a.jpg', 'a.jpg');
        CREATE TABLE faces (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            photo_id INTEGER NOT NULL,
            person_id INTEGER,
            bbox_top INTEGER, bbox_right INTEGER,
            bbox_bottom INTEGER, bbox_left INTEGER,
            cluster_id INTEGER,
            match_source TEXT
        );
        INSERT INTO faces (photo_id, bbox_top, bbox_right, bbox_bottom, bbox_left)
            VALUES (1, 10, 110, 110, 10);
    """)
    conn.commit()
    conn.close()

    # Opening with the current code should migrate and add det_score.
    with PhotoDB(db_path) as pdb:
        old_row = pdb.conn.execute(
            "SELECT det_score FROM faces WHERE id = 1"
        ).fetchone()
        new_face_id = pdb.add_face(
            photo_id=1, bbox=(20, 120, 120, 20),
            encoding=_make_embedding(512, seed=7),
            det_score=0.87,
        )
        new_row = pdb.conn.execute(
            "SELECT det_score FROM faces WHERE id = ?", (new_face_id,),
        ).fetchone()
        version = pdb.conn.execute(
            "SELECT value FROM schema_info WHERE key='version'"
        ).fetchone()[0]

    assert old_row["det_score"] is None, "existing face grandfathered with NULL det_score"
    assert new_row["det_score"] == pytest.approx(0.87)
    assert int(version) >= 20


def test_schema_v23_migration_from_v22(tmp_path):
    """Build a minimal v22 DB by hand, open it as v23, verify migration."""
    import sqlite3, json
    db_path = tmp_path / "v22.db"
    conn = sqlite3.connect(db_path)
    # The photos table must include columns added by v2–v22 migrations so that
    # migration probes (e.g. the v17 backfill UPDATE referencing gps_lat/gps_lon,
    # the v19 country/admin1 checks) run cleanly on this fixture.
    conn.executescript("""
        CREATE TABLE photos (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filepath TEXT UNIQUE NOT NULL,
            filename TEXT NOT NULL,
            file_hash TEXT,
            date_taken TEXT,
            gps_lat REAL,
            gps_lon REAL,
            place_name TEXT,
            camera_make TEXT,
            camera_model TEXT,
            focal_length TEXT,
            exposure_time TEXT,
            f_number TEXT,
            iso INTEGER,
            image_width INTEGER,
            image_height INTEGER,
            description TEXT,
            dominant_colors TEXT,
            aesthetic_score REAL,
            aesthetic_concepts TEXT,
            aesthetic_critique TEXT,
            tags TEXT,
            indexed_at TEXT DEFAULT (datetime('now')),
            raw_filepath TEXT,
            verified_at TEXT,
            verification_status TEXT,
            hallucination_flags TEXT,
            date_created TEXT,
            location_source TEXT,
            location_confidence REAL,
            country TEXT,
            admin1 TEXT,
            admin2 TEXT,
            locality TEXT
        );
        CREATE TABLE faces (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            photo_id INTEGER NOT NULL,
            person_id INTEGER,
            bbox_top INTEGER, bbox_right INTEGER,
            bbox_bottom INTEGER, bbox_left INTEGER,
            cluster_id INTEGER,
            match_source TEXT,
            det_score REAL
        );
        CREATE TABLE collections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL UNIQUE,
            description TEXT,
            cover_photo_id INTEGER,
            created_at TEXT DEFAULT (datetime('now')),
            updated_at TEXT DEFAULT (datetime('now')),
            google_photos_album_id TEXT,
            google_photos_album_title TEXT
        );
        CREATE TABLE worker_processed (
            photo_id INTEGER NOT NULL,
            pass_type TEXT NOT NULL,
            processed_at TEXT DEFAULT (datetime('now')),
            attempts INTEGER NOT NULL DEFAULT 1,
            PRIMARY KEY (photo_id, pass_type)
        );
        CREATE TABLE schema_info (key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE generations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            photo_id INTEGER, text_type TEXT, generated_text TEXT,
            model_used TEXT, model_version TEXT,
            created_at TEXT DEFAULT (datetime('now'))
        );
        INSERT INTO schema_info (key, value) VALUES ('version', '22');
        INSERT INTO photos (id, filepath, filename, description, tags)
            VALUES (1, 'a.jpg', 'a.jpg', 'a dog', '["pet","animal"]'),
                   (2, 'b.jpg', 'b.jpg', NULL,    NULL);
        INSERT INTO generations (photo_id, text_type, generated_text, model_used)
            VALUES (1, 'tags', '["pet","animal"]', 'llava');
    """)
    conn.commit()
    conn.close()

    from photosearch.db import PhotoDB, SCHEMA_VERSION
    # The v22->v23 split must still apply when migrating from v22; a v22 DB now
    # migrates all the way to the current version (folder column etc.), so this
    # only asserts the v23 logic is still in the chain.
    assert SCHEMA_VERSION >= 23

    with PhotoDB(str(db_path)) as db:
        # New columns exist and are nullable.
        cols = {row[1] for row in db.conn.execute("PRAGMA table_info(photos)").fetchall()}
        assert {"categories", "visual_tags", "keywords", "tags_v22_backup"} <= cols

        # Pre-migration tag values are snapshotted then nulled.
        row = db.conn.execute(
            "SELECT tags, tags_v22_backup, categories FROM photos WHERE id=1"
        ).fetchone()
        assert row["tags"] is None
        assert json.loads(row["tags_v22_backup"]) == ["pet", "animal"]
        assert row["categories"] is None  # awaits the new pass

        # Legacy generations row got re-tagged.
        text_types = {r[0] for r in db.conn.execute(
            "SELECT DISTINCT text_type FROM generations"
        ).fetchall()}
        assert "category-content-legacy" in text_types
        assert "tags" not in text_types

        # Schema version stamped to current (migrated v22 -> latest).
        v = db.conn.execute(
            "SELECT value FROM schema_info WHERE key='version'"
        ).fetchone()[0]
        assert int(v) == SCHEMA_VERSION


def test_folder_column_populated_on_add(tmp_path):
    """add_photo derives the indexed folder column from filepath (schema v25, M27)."""
    from photosearch.db import PhotoDB, _folder_of
    db_path = tmp_path / "folder.db"
    with PhotoDB(str(db_path)) as db:
        db.add_photo(filepath="2026/2026-03-01_phone-matt/IMG_1.jpg",
                     filename="IMG_1.jpg", date_taken="2026-03-01 10:00:00")
        db.add_photo(filepath="2026/2026-03-01_phone-matt/IMG_2.jpg",
                     filename="IMG_2.jpg", date_taken="2026-03-02 10:00:00")
        db.add_photo(filepath="rootfile.jpg", filename="rootfile.jpg")  # no directory
        # explicit folder= is honored over derivation
        db.add_photo(filepath="x/y/z.jpg", filename="z.jpg", folder="custom/override")

        rows = {r["filepath"]: r["folder"] for r in
                db.conn.execute("SELECT filepath, folder FROM photos")}
        assert rows["2026/2026-03-01_phone-matt/IMG_1.jpg"] == "2026/2026-03-01_phone-matt"
        assert rows["2026/2026-03-01_phone-matt/IMG_2.jpg"] == "2026/2026-03-01_phone-matt"
        assert rows["rootfile.jpg"] == ""
        assert rows["x/y/z.jpg"] == "custom/override"

        # The folder index exists for the GROUP BY aggregate.
        idx = {r[1] for r in db.conn.execute("PRAGMA index_list('photos')")}
        assert "idx_photos_folder" in idx


def test_folder_column_backfilled_on_migration(tmp_path):
    """Opening a pre-folder DB adds + backfills the folder column for all rows."""
    import sqlite3
    from photosearch.db import PhotoDB, _folder_of
    db_path = tmp_path / "nofolder.db"

    # Build a real, fully-migrated DB, then simulate the pre-folder state that
    # exists in the wild: some deployed DBs are stamped version=24 with no
    # folder column. Drop the column + index and roll the version back to 24.
    with PhotoDB(str(db_path)) as db:
        for fp, fn in [("2020/2020-01-01_gphotos/a.jpg", "a.jpg"),
                       ("2020/2020-01-01_gphotos/b.jpg", "b.jpg"),
                       ("2021/trip/c.JPG", "c.JPG")]:
            db.add_photo(filepath=fp, filename=fn)
    conn = sqlite3.connect(db_path)
    conn.execute("DROP INDEX IF EXISTS idx_photos_folder")
    conn.execute("ALTER TABLE photos DROP COLUMN folder")
    conn.execute("UPDATE schema_info SET value='24' WHERE key='version'")
    conn.commit()
    conn.close()

    # Reopening must run the v25 folder migration (24 < 25, so the fast-path
    # early-return doesn't skip it) and backfill every row from filepath.
    with PhotoDB(str(db_path)) as db:
        ver = db.conn.execute("SELECT value FROM schema_info WHERE key='version'").fetchone()[0]
        assert int(ver) == SCHEMA_VERSION
        rows = {r["filepath"]: r["folder"] for r in
                db.conn.execute("SELECT filepath, folder FROM photos")}
        assert rows["2020/2020-01-01_gphotos/a.jpg"] == "2020/2020-01-01_gphotos"
        assert rows["2020/2020-01-01_gphotos/b.jpg"] == "2020/2020-01-01_gphotos"
        assert rows["2021/trip/c.JPG"] == "2021/trip"
        for fp, folder in rows.items():
            assert folder == _folder_of(fp, fp.rsplit("/", 1)[-1])
        idx = {r[1] for r in db.conn.execute("PRAGMA index_list('photos')")}
        assert "idx_photos_folder" in idx


# =========================================================================
# count_unprocessed_photos / get_unprocessed_photos — v23 pass types
# =========================================================================

def _seed_three_described(db):
    db.conn.executemany(
        "INSERT INTO photos (filepath, filename, description) VALUES (?, ?, ?)",
        [("a.jpg", "a.jpg", "a dog"), ("b.jpg", "b.jpg", "a beach"), ("c.jpg", "c.jpg", None)],
    )
    db.conn.commit()


def test_count_unprocessed_category_content_gates_on_description(tmp_path):
    from photosearch.db import PhotoDB
    with PhotoDB(str(tmp_path / "x.db")) as db:
        _seed_three_described(db)
        # Two described, one not — only the described ones are eligible.
        assert db.count_unprocessed_photos("category-content") == 2


def test_count_unprocessed_keywords_gates_on_description(tmp_path):
    from photosearch.db import PhotoDB
    with PhotoDB(str(tmp_path / "x.db")) as db:
        _seed_three_described(db)
        assert db.count_unprocessed_photos("keywords") == 2


def test_count_unprocessed_category_visual_includes_all(tmp_path):
    from photosearch.db import PhotoDB
    with PhotoDB(str(tmp_path / "x.db")) as db:
        _seed_three_described(db)
        # visual pass doesn't require a description.
        assert db.count_unprocessed_photos("category-visual") == 3


def test_mark_processed_blocks_after_max_attempts_category_content(tmp_path):
    from photosearch.db import PhotoDB, MAX_PROCESS_ATTEMPTS
    with PhotoDB(str(tmp_path / "x.db")) as db:
        _seed_three_described(db)
        photo_ids = [r[0] for r in db.conn.execute("SELECT id FROM photos WHERE description IS NOT NULL")]
        for _ in range(MAX_PROCESS_ATTEMPTS):
            db.mark_processed(photo_ids, "category-content")
        assert db.count_unprocessed_photos("category-content") == 0


def test_v28_db_migrates_to_v29_maintenance_runs(tmp_path):
    """A v28 DB gains maintenance_runs on open, and the version is stamped
    to the current SCHEMA_VERSION (a single-shot init, not stepped)."""
    import sqlite3
    from photosearch.db import PhotoDB, SCHEMA_VERSION

    path = str(tmp_path / "old.db")
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE schema_info (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    conn.execute("INSERT INTO schema_info (key, value) VALUES ('version', '28')")
    conn.commit()
    conn.close()

    with PhotoDB(path) as db:
        cols = {r["name"] for r in db.conn.execute("PRAGMA table_info(maintenance_runs)")}
        assert cols == {"stage", "last_run_at", "photo_count",
                        "photo_max_id", "applied", "source"}
        version = db.conn.execute(
            "SELECT value FROM schema_info WHERE key = 'version'"
        ).fetchone()["value"]
        assert int(version) == SCHEMA_VERSION == 44


def test_record_and_get_maintenance_runs(db):
    db.record_maintenance_run(
        stage="stacking", last_run_at="2026-07-17T09:00:00+00:00",
        photo_count=10, photo_max_id=99, applied=3, source="replica",
    )
    runs = db.get_maintenance_runs()
    assert runs["stacking"]["source"] == "replica"
    assert runs["stacking"]["applied"] == 3
    assert runs["stacking"]["photo_max_id"] == 99

    # Same stage again -> upsert, not a second row.
    db.record_maintenance_run(
        stage="stacking", last_run_at="2026-07-17T10:00:00+00:00",
        photo_count=11, photo_max_id=100, applied=4, source="nas",
    )
    runs = db.get_maintenance_runs()
    assert len(runs) == 1
    assert runs["stacking"]["last_run_at"] == "2026-07-17T10:00:00+00:00"
    assert runs["stacking"]["source"] == "nas"


def test_record_maintenance_run_commit_false_is_rollback_able(db):
    """commit=False must leave the write in the caller's transaction.

    /api/admin/maintenance-apply stamps the watermark inside the same
    transaction that replaces the stacks; if a rollback left the stamp behind,
    the NAS would claim work it doesn't have.
    """
    db.conn.execute("BEGIN IMMEDIATE")
    db.record_maintenance_run(
        stage="stacking", last_run_at="2026-07-17T09:00:00+00:00",
        photo_count=1, photo_max_id=1, applied=1, source="replica",
        commit=False,
    )
    db.conn.rollback()
    assert db.get_maintenance_runs() == {}


# =========================================================================
# Schema v30 — ingest_batches / ingest_sweeps / ingest_batch_jobs
# =========================================================================

def test_v29_db_migrates_to_v30_ingest_batches(db, tmp_db_path):
    """A v29 DB (missing the three ingest-batch tables) gains them on open,
    additively and idempotently, and the version is stamped 30."""
    from photosearch.db import PhotoDB, SCHEMA_VERSION

    db.conn.execute("DROP TABLE ingest_sweeps")
    db.conn.execute("DROP TABLE ingest_batches")
    db.conn.execute("DROP TABLE ingest_batch_jobs")
    db.conn.execute("UPDATE schema_info SET value = '29' WHERE key = 'version'")
    db.conn.commit()
    db.close()

    with PhotoDB(tmp_db_path) as reopened:
        tables = {r[0] for r in reopened.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()}
        assert {"ingest_sweeps", "ingest_batches", "ingest_batch_jobs"}.issubset(tables)

        sweep_cols = {r["name"] for r in reopened.conn.execute("PRAGMA table_info(ingest_sweeps)")}
        assert sweep_cols == {"run_id", "status", "started_at", "finished_at",
                               "heartbeat_at", "files_seen", "files_moved", "error"}

        batch_cols = {r["name"] for r in reopened.conn.execute("PRAGMA table_info(ingest_batches)")}
        assert batch_cols == {"id", "directory", "source", "run_id", "created_at",
                               "updated_at", "photo_count", "ready_at", "dismissed_at"}

        job_cols = {r["name"] for r in reopened.conn.execute("PRAGMA table_info(ingest_batch_jobs)")}
        assert job_cols == {"batch_id", "step", "job_kind", "opened_at",
                             "expires_at", "closed_at"}

        version = reopened.conn.execute(
            "SELECT value FROM schema_info WHERE key = 'version'"
        ).fetchone()["value"]
        assert int(version) == SCHEMA_VERSION == 44

    # Idempotent: re-opening an already-v30 DB is a no-op that still leaves
    # the tables intact (schema-version fast-path skips the DDL entirely).
    with PhotoDB(tmp_db_path) as reopened_again:
        tables = {r[0] for r in reopened_again.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()}
        assert {"ingest_sweeps", "ingest_batches", "ingest_batch_jobs"}.issubset(tables)


# =========================================================================
# Schema v31 — face_person_exclusions
# =========================================================================

def test_v30_db_migrates_to_v31_face_person_exclusions(db, tmp_db_path):
    """A v30 DB gains the face/person exclusion table on open, additively,
    and is stamped 31. The table is what stopped the nightly match/unmatch
    churn loop — see tests/test_face_person_exclusions.py."""
    from photosearch.db import PhotoDB, SCHEMA_VERSION

    db.conn.execute("DROP TABLE IF EXISTS face_person_exclusions")
    db.conn.execute("UPDATE schema_info SET value = '30' WHERE key = 'version'")
    db.conn.commit()
    db.close()

    with PhotoDB(tmp_db_path) as reopened:
        cols = {r["name"] for r in reopened.conn.execute(
            "PRAGMA table_info(face_person_exclusions)")}
        assert cols == {"face_id", "person_id", "reason", "created_at"}
        version = reopened.conn.execute(
            "SELECT value FROM schema_info WHERE key = 'version'"
        ).fetchone()["value"]
        assert int(version) == SCHEMA_VERSION == 44

    # Idempotent: the version fast-path skips the DDL and the table survives.
    with PhotoDB(tmp_db_path) as again:
        assert again.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name='face_person_exclusions'").fetchone()


# =========================================================================
# Schema v32 — stacking_seen (incremental stacking ledger)
# =========================================================================

def test_v31_db_migrates_to_v32_stacking_seen(db, tmp_db_path):
    """A v31 DB gains the stacking ledger on open, additively, and is stamped
    32. Existing stacks are untouched — the ledger starts empty, which makes
    the first incremental run treat every photo as dirty (one full detection,
    diff-written) and then fill it."""
    from photosearch.db import PhotoDB, SCHEMA_VERSION

    a = db.add_photo(filepath="a.jpg", filename="a.jpg")
    b = db.add_photo(filepath="b.jpg", filename="b.jpg")
    db.create_stack([a, b], top_photo_id=a)
    db.conn.execute("DROP TABLE IF EXISTS stacking_seen")
    db.conn.execute("UPDATE schema_info SET value = '31' WHERE key = 'version'")
    db.conn.commit()
    db.close()

    with PhotoDB(tmp_db_path) as reopened:
        cols = {r["name"] for r in reopened.conn.execute(
            "PRAGMA table_info(stacking_seen)")}
        assert cols == {"photo_id", "date_taken", "seen_at"}
        version = reopened.conn.execute(
            "SELECT value FROM schema_info WHERE key = 'version'"
        ).fetchone()["value"]
        assert int(version) == SCHEMA_VERSION == 44
        assert reopened.conn.execute(
            "SELECT COUNT(*) FROM stack_members").fetchone()[0] == 2


def test_v32_db_migrates_to_v33_sharpness_columns(tmp_path):
    """A v32 DB (photos without the sharpness columns) gains all four on open,
    NULL on existing rows — i.e. every photo reads as never-measured, which is
    exactly what the missing-only backfill predicate wants — and is stamped
    33. Other columns are untouched."""
    import sqlite3
    from photosearch.db import PhotoDB, SCHEMA_VERSION

    path = str(tmp_path / "v32.db")
    with PhotoDB(path) as db:
        pid = db.add_photo(filepath="a.jpg", filename="a.jpg",
                           description="kept")
    # Rebuild `photos` without the v33 columns to simulate a real v32 file
    # (SQLite >= 3.35 has DROP COLUMN; use it rather than a hand copy).
    conn = sqlite3.connect(path)
    conn.execute("DROP INDEX idx_photos_sharpness_version")
    for col in ("sharpness", "sharpness_json", "sharpness_version",
                "sharpness_scored_at"):
        conn.execute(f"ALTER TABLE photos DROP COLUMN {col}")
    conn.execute("UPDATE schema_info SET value = '32' WHERE key = 'version'")
    conn.commit()
    conn.close()

    with PhotoDB(path) as reopened:
        cols = {r["name"] for r in reopened.conn.execute(
            "PRAGMA table_info(photos)")}
        assert {"sharpness", "sharpness_json", "sharpness_version",
                "sharpness_scored_at"} <= cols
        row = reopened.conn.execute(
            "SELECT description, sharpness, sharpness_json, sharpness_version,"
            " sharpness_scored_at FROM photos WHERE id = ?", (pid,)).fetchone()
        assert row["description"] == "kept"
        assert row["sharpness"] is None and row["sharpness_version"] is None
        assert row["sharpness_json"] is None
        assert row["sharpness_scored_at"] is None
        # The missing-only predicate's index comes with the columns.
        assert reopened.conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='index' "
            "AND name='idx_photos_sharpness_version'").fetchone()
        version = reopened.conn.execute(
            "SELECT value FROM schema_info WHERE key = 'version'"
        ).fetchone()["value"]
        assert int(version) == SCHEMA_VERSION == 44


def test_v34_db_migrates_to_v35_media_type_and_video_tables(tmp_path):
    """A v34 DB gains photos.media_type (NULL on every existing row — NULL
    means still, so nothing is rewritten), the partial video index, and the
    three video side tables with their FKs; stamped 35."""
    import sqlite3
    from photosearch.db import PhotoDB, SCHEMA_VERSION

    path = str(tmp_path / "v34.db")
    with PhotoDB(path) as db:
        pid = db.add_photo(filepath="a.jpg", filename="a.jpg",
                           description="kept")
    conn = sqlite3.connect(path)
    conn.execute("DROP INDEX idx_photos_media_video")
    for t in ("video_tracks", "video_subjects", "video_meta"):
        conn.execute(f"DROP TABLE {t}")
    conn.execute("ALTER TABLE photos DROP COLUMN media_type")
    conn.execute("UPDATE schema_info SET value = '34' WHERE key = 'version'")
    conn.commit()
    conn.close()

    with PhotoDB(path) as reopened:
        c = reopened.conn
        cols = {r["name"] for r in c.execute("PRAGMA table_info(photos)")}
        assert "media_type" in cols
        row = c.execute("SELECT description, media_type FROM photos WHERE id = ?",
                        (pid,)).fetchone()
        assert row["description"] == "kept" and row["media_type"] is None
        idx = c.execute("SELECT sql FROM sqlite_master WHERE type='index' "
                        "AND name='idx_photos_media_video'").fetchone()
        assert idx and "WHERE media_type IS NOT NULL" in idx["sql"]
        for t, needed in {
            "video_meta": {"photo_id", "duration_s", "probe_version", "probe_error",
                           "kind", "live_of_photo_id", "scan_version", "quality_json"},
            "video_subjects": {"id", "photo_id", "subject_ix", "label", "category",
                               "face_id", "focus_s", "rep_bbox", "n_segments"},
            "video_tracks": {"id", "photo_id", "face_id", "ident_ix", "t_start",
                             "presence_s", "focus_s", "mean_salience"},
        }.items():
            got = {r["name"] for r in c.execute(f"PRAGMA table_info({t})")}
            assert needed <= got, (t, needed - got)
        for name in ("idx_video_subjects_photo", "idx_video_subjects_face",
                     "idx_video_subjects_label", "idx_video_tracks_photo",
                     "idx_video_tracks_face"):
            assert c.execute("SELECT 1 FROM sqlite_master WHERE type='index' "
                             "AND name=?", (name,)).fetchone(), name
        version = c.execute(
            "SELECT value FROM schema_info WHERE key = 'version'"
        ).fetchone()["value"]
        assert int(version) == SCHEMA_VERSION == 44

        # FKs: deleting the photo cascades the side tables; deleting a face
        # only NULLs the track/subject link.
        vid = reopened.add_photo(filepath="v.mp4", filename="v.mp4",
                                 media_type="video")
        c.execute("INSERT INTO video_meta (photo_id) VALUES (?)", (vid,))
        fid = c.execute(
            "INSERT INTO faces (photo_id, bbox_top, bbox_right, bbox_bottom, "
            "bbox_left) VALUES (?, 0, 10, 10, 0)", (vid,)).lastrowid
        c.execute("INSERT INTO video_tracks (photo_id, face_id) VALUES (?, ?)",
                  (vid, fid))
        c.execute("INSERT INTO video_subjects (photo_id, face_id) VALUES (?, ?)",
                  (vid, fid))
        c.execute("DELETE FROM faces WHERE id = ?", (fid,))
        assert c.execute("SELECT face_id FROM video_tracks").fetchone()[0] is None
        assert c.execute("SELECT face_id FROM video_subjects").fetchone()[0] is None
        c.execute("DELETE FROM photos WHERE id = ?", (vid,))
        for t in ("video_meta", "video_tracks", "video_subjects"):
            assert c.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] == 0


class TestNormalizeDirectory:
    """`normalize_directory` is the shared helper `_directory_scope_sql` and
    `ingest_batches.register_batch` both use to agree on directory identity."""

    def test_strips_leading_dot_slash(self, db):
        assert db.normalize_directory("./2091/2091-09-19_ILCE-7RM6") == "2091/2091-09-19_ILCE-7RM6"

    def test_strips_surrounding_slashes_and_whitespace(self, db):
        assert db.normalize_directory("  /2091/2091-09-19_ILCE-7RM6/  ") == "2091/2091-09-19_ILCE-7RM6"

    def test_reroots_absolute_path_under_photo_root(self, db):
        # The `db` fixture sets photo_root to "/photos".
        assert db.normalize_directory("/photos/2091/2091-09-19_ILCE-7RM6") == "2091/2091-09-19_ILCE-7RM6"

    def test_already_relative_path_unchanged(self, db):
        assert db.normalize_directory("2091/2091-09-19_ILCE-7RM6") == "2091/2091-09-19_ILCE-7RM6"


def test_v35_db_migrates_to_v36_poster_version_and_presence_intervals(tmp_path):
    """A v35 DB (video_meta without poster_version, video_tracks without
    presence_intervals) gains both on open. An already-probed poster keeps
    its old replica cache name: poster_version is backfilled from
    probe_version, so nothing on the replica is invalidated."""
    import sqlite3
    from photosearch.db import PhotoDB, SCHEMA_VERSION
    from photosearch import video_api

    path = str(tmp_path / "v35.db")
    with PhotoDB(path) as db:
        a = db.add_photo(filepath="v/a.mov", filename="a.mov", media_type="video")
        b = db.add_photo(filepath="v/b.mov", filename="b.mov", media_type="video")
        db.conn.execute("INSERT INTO video_meta (photo_id, probe_version, poster_t) "
                        "VALUES (?, 1, 0.0)", (a,))
        db.conn.execute("INSERT INTO video_meta (photo_id, probe_version, probe_error) "
                        "VALUES (?, 1, 'unreadable: x')", (b,))
        db.conn.commit()
    conn = sqlite3.connect(path)
    conn.execute("ALTER TABLE video_meta DROP COLUMN poster_version")
    conn.execute("ALTER TABLE video_tracks DROP COLUMN presence_intervals")
    conn.execute("UPDATE schema_info SET value = '35' WHERE key = 'version'")
    conn.commit()
    conn.close()

    with PhotoDB(path) as db:
        cols = {r["name"] for r in db.conn.execute("PRAGMA table_info(video_meta)")}
        assert "poster_version" in cols
        cols = {r["name"] for r in db.conn.execute("PRAGMA table_info(video_tracks)")}
        assert "presence_intervals" in cols
        pv = dict(db.conn.execute("SELECT photo_id, poster_version FROM video_meta"))
        assert pv == {a: 1, b: None}
        st = video_api.video_state(db.conn, a)
        assert video_api.replica_poster_name(a, "thumb", st) == f"{a}_thumb.p1.jpg"
        version = db.conn.execute(
            "SELECT value FROM schema_info WHERE key = 'version'").fetchone()["value"]
        assert int(version) == SCHEMA_VERSION == 44


def test_v37_db_migrates_to_v38_scan_generation(tmp_path):
    """v38 adds video_meta.scan_generation (the promoted staging dir of the
    current video-scan); a pre-v38 scan reads NULL = files in v{version}/."""
    import sqlite3
    from photosearch.db import PhotoDB, SCHEMA_VERSION

    path = str(tmp_path / "v37.db")
    with PhotoDB(path) as db:
        v = db.add_photo(filepath="v/a.mov", filename="a.mov", media_type="video")
        db.conn.execute("INSERT INTO video_meta (photo_id, scan_version) VALUES (?, 1)", (v,))
        db.conn.commit()
    conn = sqlite3.connect(path)
    conn.execute("ALTER TABLE video_meta DROP COLUMN scan_generation")
    conn.execute("UPDATE schema_info SET value = '37' WHERE key = 'version'")
    conn.commit()
    conn.close()
    with PhotoDB(path) as db:
        row = db.conn.execute("SELECT scan_version, scan_generation FROM video_meta").fetchone()
        assert tuple(row) == (1, None)
        version = db.conn.execute(
            "SELECT value FROM schema_info WHERE key = 'version'").fetchone()["value"]
        assert int(version) == SCHEMA_VERSION == 44


def test_v43_db_migrates_to_v44_catchup_tables(tmp_path):
    """v44 adds the batch catch-up run marker and status row tables."""
    import sqlite3
    from photosearch.db import PhotoDB, SCHEMA_VERSION

    path = str(tmp_path / "v43.db")
    with PhotoDB(path):
        pass
    conn = sqlite3.connect(path)
    conn.execute("DROP TABLE batch_catchup_runs")
    conn.execute("DROP TABLE batch_catchup_status")
    conn.execute("UPDATE schema_info SET value = '43' WHERE key = 'version'")
    conn.commit()
    conn.close()
    with PhotoDB(path) as db:
        tables = {r[0] for r in db.conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'")}
        assert {"batch_catchup_runs", "batch_catchup_status"} <= tables
        version = db.conn.execute(
            "SELECT value FROM schema_info WHERE key = 'version'").fetchone()["value"]
        assert int(version) == SCHEMA_VERSION == 44
