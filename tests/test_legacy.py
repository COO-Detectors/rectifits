"""Legacy keys, deprecation markers, dropping and restoring deprecated cards."""

import pytest
from astropy.io import fits

from rectifits.library import Rectifier
from rectifits.ops import Operations
from rectifits.revision import RevisionGraph

LEGACY = ["integrate_illum_ms", "SEQNUM", "etime_illum", "OLDKEY"]


def header_file(tmp_path):
    h = fits.Header()
    h["SEQNUM"] = ("15", "sequence number")
    h.append(("integrate_illum_ms", 800))
    h.append(("etime_illum", "0.8"))
    h["OLDKEY"] = 1
    h["OTHER"] = "x"
    p = tmp_path / "f.fits"
    fits.PrimaryHDU(header=h).writeto(p)
    return p


def cards(hdul, unit=0):
    return [(c.keyword, c.value, c.comment) for c in hdul[unit].header.cards]


def images(hdul, unit=0):
    """Cards as they would be written (comments longer than the card are cut)."""
    return [c.image for c in hdul[unit].header.cards if c.keyword != "RECTREV"]


def write(versions, name, body):
    versions.mkdir(exist_ok=True)
    (versions / name).write_text(body)


@pytest.fixture
def rf(tmp_path):
    v = tmp_path / "versions"
    write(v, "r1.py", '''
revision = "r1"
down_revision = None
def upgrade(op):
    op.rename("integrate_illum_ms", "ARC integrate_illum_ms")
    op.set("SEQNUM", int(op.get("SEQNUM")))
    op.transform("etime_illum", float)
    op.rename("etime_illum", "ETIME_ILLUM")      # case only: skipped for legacy keys
    op.delete("OLDKEY")
def downgrade(op):
    op.rename("ARC integrate_illum_ms", "integrate_illum_ms")
    op.set("SEQNUM", str(op.get("SEQNUM")))
    op.set("etime_illum", str(op.get("etime_illum")))
''')
    write(v, "r2.py", '''
revision = "r2"
down_revision = "r1"
def upgrade(op):
    op.drop_deprecated(["r1"])
def downgrade(op):
    op.restore_dropped()
''')
    return Rectifier(RevisionGraph.from_directory(v), legacy_keys=LEGACY, versions=v)


def test_legacy_cards_kept_and_fixed_copies_added(rf, tmp_path):
    with fits.open(header_file(tmp_path)) as hdul:
        rf.upgrade(hdul, "r1")
        h = hdul[0].header
        kw = [c.keyword for c in h.cards]
        # originals untouched in value, with machine-readable markers
        assert h["integrate_illum_ms"] == 800
        assert h.comments["integrate_illum_ms"] == "DEPRECATED[r1]: use ARC integrate_illum_ms"
        assert h["SEQNUM"] == "15"
        assert h.comments["SEQNUM"] == "DEPRECATED[r1]: use FIX SEQNUM | sequence number"
        assert h["etime_illum"] == "0.8"
        assert h.comments["OLDKEY"] == "DEPRECATED[r1]: obsolete"
        # fixed copies directly after their originals
        assert kw.index("ARC integrate_illum_ms") == kw.index("integrate_illum_ms") + 1
        assert kw.index("FIX SEQNUM") == kw.index("SEQNUM") + 1
        assert h["FIX SEQNUM"] == 15 and h.comments["FIX SEQNUM"] == "sequence number"
        assert h["FIX ETIME_ILLUM"] == 0.8
        assert "HIERARCH FIX SEQNUM = 15" in h.cards[kw.index("FIX SEQNUM")].image


def test_op_reads_fixed_values_and_lists_deprecations(rf, tmp_path):
    with fits.open(header_file(tmp_path)) as hdul:
        rf.upgrade(hdul, "r1")
        from rectifits.adapters.fits import FitsAdapter

        op = Operations(FitsAdapter.from_hdulist(hdul), legacy=frozenset(LEGACY))
        assert op.get("SEQNUM") == 15 and op.get_raw("SEQNUM") == "15"
        deps = {d.key: (d.revision, d.replacement) for d in op.deprecated()}
        assert deps == {
            "SEQNUM": ("r1", "FIX SEQNUM"),
            "integrate_illum_ms": ("r1", "ARC integrate_illum_ms"),
            "etime_illum": ("r1", "FIX ETIME_ILLUM"),
            "OLDKEY": ("r1", None),
        }


def test_downgrade_restores_exactly(rf, tmp_path):
    with fits.open(header_file(tmp_path)) as hdul:
        before = cards(hdul)
        rf.upgrade(hdul, "r1")
        rf.downgrade(hdul, "base")
        after = [c for c in cards(hdul) if c[0] != "RECTREV"]
    # r1's downgrade never un-deletes OLDKEY, so its marker stays; the rest is exact
    assert [c for c in after if c[0] != "OLDKEY"] == [c for c in before if c[0] != "OLDKEY"]
    assert dict((k, c) for k, _, c in after)["OLDKEY"] == "DEPRECATED[r1]: obsolete"


def test_drop_and_restore_deprecated(rf, tmp_path):
    with fits.open(header_file(tmp_path)) as hdul:
        rf.upgrade(hdul, "r1")
        at_r1 = images(hdul)
        rf.upgrade(hdul, "r2")
        h = hdul[0].header
        assert "integrate_illum_ms" not in h and "SEQNUM" not in h and "OLDKEY" not in h
        assert h["ARC integrate_illum_ms"] == 800 and h["FIX SEQNUM"] == 15
        archive = [t for t in hdul[0].header["HISTORY"] if str(t).startswith("RFDROP r2 ")]
        assert len(archive) >= 4 and all(len(str(t)) <= 72 for t in archive)
        rf.downgrade(hdul, "r1")
        restored = images(hdul)
    assert restored == at_r1


def test_failure_rolls_back_legacy_edits(rf, tmp_path):
    (rf.versions / "r3.py").write_text(
        'revision = "r3"\ndown_revision = "r2"\n'
        'def upgrade(op):\n    op.rename("OTHER", "NEWOTHER")\n    raise RuntimeError("boom")\n'
    )
    rf.graph = RevisionGraph.from_directory(rf.versions)
    with fits.open(header_file(tmp_path)) as hdul:
        before = cards(hdul)
        with pytest.raises(RuntimeError):
            rf.upgrade(hdul)
        assert cards(hdul) == before


def test_long_revision_ids_and_hierarch_cards_roundtrip(tmp_path):
    from rectifits.adapters.fits import FitsAdapter

    h = fits.Header()
    h.append(("summit_sci_is_integrating_long_name", "a fairly long string value here"))
    hdul = fits.HDUList([fits.PrimaryHDU(header=h)])
    op = Operations(FitsAdapter.from_hdulist(hdul), revision="3f9a1c2b7d10")
    op.deprecate("summit_sci_is_integrating_long_name", reason="test")
    image_before = [c.image for c in hdul[0].header.cards]
    op.revision = "8c1d0e4f2a93aa"
    assert op.drop_deprecated() == 1
    assert all(len(str(t)) <= 72 for t in hdul[0].header["HISTORY"])
    assert op.restore_dropped() == 1
    assert [c.image for c in hdul[0].header.cards if c.keyword != "HISTORY"] == image_before


def test_undeprecate_restores_comment():
    from rectifits.adapters.fits import FitsAdapter

    hdul = fits.HDUList([fits.PrimaryHDU()])
    hdul[0].header["DETSEC"] = ("[1:2,1:2]", "old meaning")
    op = Operations(FitsAdapter.from_hdulist(hdul), revision="r9")
    op.deprecate("DETSEC", replacement="DATASEC")
    assert hdul[0].header.comments["DETSEC"] == "DEPRECATED[r9]: use DATASEC | old meaning"
    assert op.undeprecate("DETSEC") and hdul[0].header.comments["DETSEC"] == "old meaning"
    assert not op.undeprecate("DETSEC")


def test_set_comment_keeps_deprecation_marker():
    from rectifits.adapters.fits import FitsAdapter

    hdul = fits.HDUList([fits.PrimaryHDU()])
    h = hdul[0].header
    h["T_DET_1"] = -113.0
    h["SEQNUM"] = "15"
    op = Operations(FitsAdapter.from_hdulist(hdul), revision="r1", legacy=frozenset(["SEQNUM"]))
    op.set("SEQNUM", 15)
    assert op.set_comment("T_DET_1", "[deg C] detector temperature")
    assert h.comments["T_DET_1"] == "[deg C] detector temperature"
    assert op.set_comment("SEQNUM", "image number in the sequence")
    assert h.comments["SEQNUM"] == "DEPRECATED[r1]: use FIX SEQNUM | image number in the sequence"
    assert op.deprecated()[0].original_comment == "image number in the sequence"
    assert not op.set_comment("NOPE", "x")
    n = len(op.changes)
    op.revert(op.changes)
    assert h.comments["T_DET_1"] == "" and h.comments["SEQNUM"] == "" and "FIX SEQNUM" not in h and n


def test_force_delete_of_legacy_key():
    from rectifits.adapters.fits import FitsAdapter

    hdul = fits.HDUList([fits.PrimaryHDU()])
    op = Operations(FitsAdapter.from_hdulist(hdul), revision="r1", legacy=frozenset(["IMAGE_TYPE"]))
    op.set("IMAGE_TYPE", "FLAT", "created")  # absent legacy key: plain create
    assert hdul[0].header["IMAGE_TYPE"] == "FLAT"
    op.delete("IMAGE_TYPE")
    assert "IMAGE_TYPE" in hdul[0].header  # only marked
    op.delete("IMAGE_TYPE", force=True)
    assert "IMAGE_TYPE" not in hdul[0].header


def test_roundtrip_through_disk_with_truncated_markers(tmp_path):
    """Markers and comments longer than the card are cut when written; downgrades must
    still recognise them."""
    v = tmp_path / "versions"
    write(v, "a.py", '''
revision = "longrevision01"
down_revision = None
def upgrade(op):
    op.rename("integrate_illum_ms", "ARC integrate_illum_ms")
    op.rename("DETSEC", "OLD_DETSEC_FROM_THE_WRITER")
    op.deprecate("OLD_DETSEC_FROM_THE_WRITER", replacement="DATASEC_REPLACEMENT_KEY")
    op.set("NOTE", 1.0, "a comment far too long to fit on this card next to its value, so FITS cuts it")
def downgrade(op):
    if op.comment_is("NOTE", "a comment far too long to fit on this card next to its value, so FITS cuts it"):
        op.delete("NOTE")
    op.undeprecate("OLD_DETSEC_FROM_THE_WRITER")
    op.rename("OLD_DETSEC_FROM_THE_WRITER", "DETSEC")
    op.rename("ARC integrate_illum_ms", "integrate_illum_ms")
''')
    rf = Rectifier(RevisionGraph.from_directory(v), legacy_keys=["integrate_illum_ms"], versions=v)
    h = fits.Header()
    h.append(("integrate_illum_ms", 800))
    h["DETSEC"] = "[-1:-4106:-1,-50:-1075:-1]"
    original = [(c.keyword, c.value, c.comment) for c in h.cards]
    path = tmp_path / "f.fits"
    with fits.HDUList([fits.PrimaryHDU(header=h)]) as hdul:
        rf.upgrade(hdul)
        hdul.writeto(path)
    with fits.open(path) as hdul:
        marker = hdul[0].header.comments["integrate_illum_ms"]
        assert marker.startswith("DEPRECATED[longrevision01]: use ARC") and not marker.endswith("_ms")  # cut
        rf.downgrade(hdul, "base")
        after = [(c.keyword, c.value, c.comment) for c in hdul[0].header.cards
                 if c.keyword not in ("RECTREV", "SIMPLE", "BITPIX", "NAXIS", "EXTEND")]
    assert after == original, after


def test_drop_duplicates_and_duplicate_round_trip():
    """A repeated identical card is removed, and op.duplicate puts it back where it was."""
    from astropy.io import fits

    from rectifits.adapters.fits import FitsAdapter
    from rectifits.ops import Operations

    h = fits.Header()
    h["EXTNAME"] = "Segment00"
    h["DATASEC"] = "[11:522,1:2002]"
    h.append(("EXTNAME", "Segment00"))
    h["CHANNEL"] = 1
    h.append(("OTHER", 1))
    h.append(("OTHER", 2))  # differing repeat: kept
    hdul = fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(header=h)])
    before = [c.image for c in hdul[1].header.cards]
    op = Operations(FitsAdapter.from_hdulist(hdul))
    assert op.drop_duplicates("EXTNAME", unit=1) == 1
    assert op.drop_duplicates("OTHER", unit=1) == 0
    assert [c.keyword for c in hdul[1].header.cards].count("EXTNAME") == 1
    assert op.duplicate("EXTNAME", before="CHANNEL", unit=1)
    assert [c.image for c in hdul[1].header.cards] == before


def _op(cards, legacy=()):
    from rectifits.adapters.fits import FitsAdapter

    hdul = fits.HDUList([fits.PrimaryHDU(header=fits.Header([fits.Card(*c) for c in cards]))])
    return Operations(FitsAdapter.from_hdulist(hdul), revision="r1", legacy=frozenset(legacy)), hdul


@pytest.mark.parametrize("new_is_legacy_too", [False, True])
def test_overwriting_a_legacy_key_keeps_its_card(new_is_legacy_too):
    op, hdul = _op([("SEQNUM", "15", "as written"), ("NEWSEQ", 15, "typed")],
                   ["SEQNUM"] + ["NEWSEQ"] * new_is_legacy_too)
    before = cards(hdul)
    assert op.rename("NEWSEQ", "SEQNUM", overwrite=True)
    h = hdul[0].header
    assert h["SEQNUM"] == "15" and h.comments["SEQNUM"] == "DEPRECATED[r1]: use FIX SEQNUM | as written"
    assert h["FIX SEQNUM"] == 15 and h.comments["FIX SEQNUM"] == "typed"
    assert ("NEWSEQ" in h) == new_is_legacy_too
    op.revert(op.changes)
    assert sorted(map(str, cards(hdul))) == sorted(map(str, before))


def test_rename_back_onto_a_later_duplicate_of_a_legacy_key():
    """The deprecated card may not be the first of its name."""
    op, hdul = _op([("SEQNUM", 1), ("X", 0), ("SEQNUM", 2, "second")], ["SEQNUM"])
    before = cards(hdul)
    op.rename("SEQNUM", "ARC seq", nth=1)
    assert op.rename("ARC seq", "SEQNUM", duplicate_ok=True)
    assert cards(hdul) == before


def test_drop_duplicates_and_duplicate_with_nth():
    op, hdul = _op([("ILLUM", "True"), ("ILLUM", 1, "archon"), ("ILLUM", 1, "archon"), ("END_", 0)])
    before = cards(hdul)
    assert op.drop_duplicates("ILLUM") == 0  # nothing repeats the first card
    assert op.drop_duplicates("ILLUM", nth=1) == 1
    assert op.get_all("ILLUM") == ["True", 1]
    assert op.duplicate("ILLUM", before="END_", nth=1)
    assert cards(hdul) == before


def test_undoing_a_rename_restores_the_cards_own_spelling():
    op, hdul = _op([("SCISTART", 0)])
    before = [c.image for c in hdul[0].header.cards]
    op.rename("SciStart", "ARC SciStart")
    op.revert(op.changes)
    assert [c.image for c in hdul[0].header.cards] == before
