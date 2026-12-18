"""Pure-stdlib ECMA-376 OpenXML `.pptx` exporter and archive/XML integrity validator.

Zero third-party dependencies (no `python-pptx` required): constructs a valid
ZIP container of OpenXML presentation parts (`presentation.xml`, `slideMaster`,
`slideLayout`, `theme1`, `slideN.xml`, `notesSlideN.xml`, `[Content_Types].xml`,
and all `.rels` manifests) ready for PowerPoint, WPS, Keynote, and LibreOffice.
"""

from __future__ import annotations

import io
import posixpath
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

# 16:9 widescreen slide canvas in EMUs (1 inch = 914400 EMU)
_SLIDE_CX = 12192000  # 13.333 in
_SLIDE_CY = 6858000   # 7.5 in

_NS_CT = "http://schemas.openxmlformats.org/package/2006/content-types"
_NS_REL = "http://schemas.openxmlformats.org/package/2006/relationships"
_NS_A = "http://schemas.openxmlformats.org/drawingml/2006/main"
_NS_R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_NS_P = "http://schemas.openxmlformats.org/presentationml/2006/main"


def _xml_escape(text: str) -> str:
    return escape(str(text or ""), {'"': "&quot;", "'": "&apos;"})


def _content_types_xml(slide_count: int, notes_indices: list[int]) -> str:
    overrides = [
        '<Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>',
        '<Override PartName="/ppt/presProps.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presProps+xml"/>',
        '<Override PartName="/ppt/viewProps.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.viewProps+xml"/>',
        '<Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>',
        '<Override PartName="/ppt/tableStyles.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.tableStyles+xml"/>',
        '<Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/>',
        '<Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/>',
        '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>',
        '<Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>',
    ]
    for i in range(1, slide_count + 1):
        overrides.append(
            f'<Override PartName="/ppt/slides/slide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>'
        )
    if notes_indices:
        overrides.append(
            '<Override PartName="/ppt/notesMasters/notesMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.notesMaster+xml"/>'
        )
        for i in notes_indices:
            overrides.append(
                f'<Override PartName="/ppt/notesSlides/notesSlide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.notesSlide+xml"/>'
            )
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<Types xmlns="{_NS_CT}">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        + "".join(overrides)
        + "</Types>"
    )


def _root_rels_xml() -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<Relationships xmlns="{_NS_REL}">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/>'
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>'
        '<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>'
        "</Relationships>"
    )


def _core_props_xml(title: str, author: str) -> str:
    now = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/" '
        'xmlns:dcterms="http://purl.org/dc/terms/" '
        'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
        f"<dc:title>{_xml_escape(title)}</dc:title>"
        f"<dc:creator>{_xml_escape(author)}</dc:creator>"
        f'<dcterms:created xsi:type="dcterms:W3CDTF">{now}</dcterms:created>'
        f'<dcterms:modified xsi:type="dcterms:W3CDTF">{now}</dcterms:modified>'
        "</cp:coreProperties>"
    )


def _app_props_xml(slide_count: int) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties" '
        'xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes">'
        "<Application>Nexus Agent OS OpenXML Exporter</Application>"
        "<PresentationFormat>On-screen Show (16:9)</PresentationFormat>"
        f"<Slides>{slide_count}</Slides>"
        "</Properties>"
    )


def _presentation_xml(slide_count: int, has_notes: bool) -> str:
    sld_ids = "".join(
        f'<p:sldId id="{256 + i}" r:id="rId{1 + i}"/>' for i in range(1, slide_count + 1)
    )
    notes_tag = (
        f'<p:notesMasterIdLst><p:notesMasterId r:id="rId{slide_count + 5}"/></p:notesMasterIdLst>'
        if has_notes
        else ""
    )
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<p:presentation xmlns:a="{_NS_A}" xmlns:r="{_NS_R}" xmlns:p="{_NS_P}">'
        '<p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>'
        f"{notes_tag}"
        f"<p:sldIdLst>{sld_ids}</p:sldIdLst>"
        f'<p:sldSz cx="{_SLIDE_CX}" cy="{_SLIDE_CY}" type="screen16x9"/>'
        '<p:notesSz cx="6858000" cy="9144000"/>'
        "</p:presentation>"
    )


def _presentation_rels_xml(slide_count: int, has_notes: bool) -> str:
    rels = [
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="slideMasters/slideMaster1.xml"/>'
    ]
    for i in range(1, slide_count + 1):
        rels.append(
            f'<Relationship Id="rId{1 + i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide{i}.xml"/>'
        )
    rels.append(
        f'<Relationship Id="rId{slide_count + 2}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/presProps" Target="presProps.xml"/>'
    )
    rels.append(
        f'<Relationship Id="rId{slide_count + 3}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/viewProps" Target="viewProps.xml"/>'
    )
    rels.append(
        f'<Relationship Id="rId{slide_count + 4}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="theme/theme1.xml"/>'
    )
    if has_notes:
        rels.append(
            f'<Relationship Id="rId{slide_count + 5}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesMaster" Target="notesMasters/notesMaster1.xml"/>'
        )
    rels.append(
        f'<Relationship Id="rId{slide_count + 6}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/tableStyles" Target="tableStyles.xml"/>'
    )
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<Relationships xmlns="{_NS_REL}">' + "".join(rels) + "</Relationships>"
    )


def _theme_xml() -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<a:theme xmlns:a="{_NS_A}" name="NexusTheme">'
        "<a:themeElements>"
        '<a:clrScheme name="Nexus">'
        '<a:dk1><a:srgbClr val="0F172A"/></a:dk1>'
        '<a:lt1><a:srgbClr val="FFFFFF"/></a:lt1>'
        '<a:dk2><a:srgbClr val="1E3A8A"/></a:dk2>'
        '<a:lt2><a:srgbClr val="F1F5F9"/></a:lt2>'
        '<a:accent1><a:srgbClr val="2563EB"/></a:accent1>'
        '<a:accent2><a:srgbClr val="0EA5E9"/></a:accent2>'
        '<a:accent3><a:srgbClr val="10B981"/></a:accent3>'
        '<a:accent4><a:srgbClr val="F59E0B"/></a:accent4>'
        '<a:accent5><a:srgbClr val="8B5CF6"/></a:accent5>'
        '<a:accent6><a:srgbClr val="F43F5E"/></a:accent6>'
        '<a:hlink><a:srgbClr val="2563EB"/></a:hlink>'
        '<a:folHlink><a:srgbClr val="7C3AED"/></a:folHlink>'
        "</a:clrScheme>"
        '<a:fontScheme name="NexusFonts">'
        '<a:majorFont><a:latin typeface="Microsoft YaHei"/><a:ea typeface="Microsoft YaHei"/><a:cs typeface="Microsoft YaHei"/></a:majorFont>'
        '<a:minorFont><a:latin typeface="Microsoft YaHei"/><a:ea typeface="Microsoft YaHei"/><a:cs typeface="Microsoft YaHei"/></a:minorFont>'
        "</a:fontScheme>"
        '<a:fmtScheme name="NexusFmt"><a:fillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:fillStyleLst>'
        '<a:lnStyleLst><a:ln w="9525"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln><a:ln w="19050"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln><a:ln w="25400"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln></a:lnStyleLst>'
        '<a:effectStyleLst><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle></a:effectStyleLst>'
        '<a:bgFillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:bgFillStyleLst>'
        "</a:fmtScheme>"
        "</a:themeElements></a:theme>"
    )


def _slide_master_xml() -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<p:sldMaster xmlns:a="{_NS_A}" xmlns:r="{_NS_R}" xmlns:p="{_NS_P}">'
        '<p:cSld><p:bg><p:bgRef idx="1001"><a:schemeClr val="bg1"/></p:bgRef></p:bg>'
        '<p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        "<p:grpSpPr/></p:spTree></p:cSld>"
        '<p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" '
        'accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>'
        '<p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst>'
        "</p:sldMaster>"
    )


def _slide_master_rels_xml() -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<Relationships xmlns="{_NS_REL}">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>'
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="../theme/theme1.xml"/>'
        "</Relationships>"
    )


def _slide_layout_xml() -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<p:sldLayout xmlns:a="{_NS_A}" xmlns:r="{_NS_R}" xmlns:p="{_NS_P}" type="blank" preserve="1">'
        '<p:cSld name="Blank"><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        "<p:grpSpPr/></p:spTree></p:cSld>"
        '<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>'
        "</p:sldLayout>"
    )


def _slide_layout_rels_xml() -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<Relationships xmlns="{_NS_REL}">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="../slideMasters/slideMaster1.xml"/>'
        "</Relationships>"
    )


def _notes_master_xml() -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<p:notesMaster xmlns:a="{_NS_A}" xmlns:r="{_NS_R}" xmlns:p="{_NS_P}">'
        '<p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        "<p:grpSpPr/></p:spTree></p:cSld>"
        '<p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" '
        'accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>'
        "</p:notesMaster>"
    )


def _notes_master_rels_xml() -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<Relationships xmlns="{_NS_REL}">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="../theme/theme1.xml"/>'
        "</Relationships>"
    )


def _rect_shape(sp_id: int, x: int, y: int, cx: int, cy: int, fill_hex: str) -> str:
    return (
        f'<p:sp><p:nvSpPr><p:cNvPr id="{sp_id}" name="Shape{sp_id}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
        f'<p:spPr><a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
        f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
        f'<a:solidFill><a:srgbClr val="{fill_hex}"/></a:solidFill><a:ln><a:noFill/></a:ln></p:spPr>'
        "</p:sp>"
    )


def _textbox_shape(
    sp_id: int, x: int, y: int, cx: int, cy: int, paragraphs: list[tuple[str, int, str, bool]]
) -> str:
    paras_xml = []
    for text, sz_pt, color_hex, bold in paragraphs:
        b_attr = ' b="1"' if bold else ""
        paras_xml.append(
            f'<a:p><a:pPr><a:spcAft><a:spcPts val="1000"/></a:spcAft></a:pPr>'
            f'<a:r><a:rPr lang="zh-CN" sz="{sz_pt * 100}"{b_attr} dirty="0">'
            f'<a:solidFill><a:srgbClr val="{color_hex}"/></a:solidFill>'
            f'<a:latin typeface="Microsoft YaHei"/><a:ea typeface="Microsoft YaHei"/></a:rPr>'
            f"<a:t>{_xml_escape(text)}</a:t></a:r></a:p>"
        )
    return (
        f'<p:sp><p:nvSpPr><p:cNvPr id="{sp_id}" name="TextBox{sp_id}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>'
        f'<p:spPr><a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
        '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/><a:ln><a:noFill/></a:ln></p:spPr>'
        f'<p:txBody><a:bodyPr wrap="square"/><a:lstStyle/>{"".join(paras_xml)}</p:txBody></p:sp>'
    )


def _slide_xml(slide: dict[str, Any], index: int, total: int) -> str:
    layout = str(slide.get("layout", "content"))
    title = str(slide.get("title", f"Slide {index}"))
    bullets = [str(b) for b in (slide.get("bullets") or [])]

    if layout == "cover":
        bg_hex = "0F172A"
        shapes = (
            _rect_shape(2, 0, 0, 220000, _SLIDE_CY, "2563EB")
            + _textbox_shape(
                3, 900000, 1450000, 10200000, 500000,
                [(f"NEXUS AGENT OS · {total} SLIDES", 13, "60A5FA", True)],
            )
            + _textbox_shape(4, 900000, 2000000, 10200000, 1900000, [(title, 38, "FFFFFF", True)])
            + _textbox_shape(
                5, 900000, 4100000, 10000000, 1600000,
                [(b, 18, "CBD5E1", False) for b in bullets],
            )
        )
    else:
        bg_hex = "FFFFFF"
        bullet_paras = [(f"•  {b}", 19, "1E293B", False) for b in bullets] or [("•  （本页暂无要点）", 18, "64748B", False)]
        shapes = (
            _rect_shape(2, 0, 0, _SLIDE_CX, 140000, "1D4ED8")
            + _textbox_shape(
                3, 760000, 380000, 2400000, 420000,
                [(f"{index:02d} / {total:02d}", 12, "2563EB", True)],
            )
            + _textbox_shape(4, 760000, 780000, 10600000, 900000, [(title, 28, "0F172A", True)])
            + _rect_shape(5, 760000, 1620000, 10600000, 28000, "E2E8F0")
            + _textbox_shape(6, 760000, 1920000, 10600000, 4300000, bullet_paras)
        )

    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<p:sld xmlns:a="{_NS_A}" xmlns:r="{_NS_R}" xmlns:p="{_NS_P}">'
        f'<p:cSld><p:bg><p:bgPr><a:solidFill><a:srgbClr val="{bg_hex}"/></a:solidFill><a:effectLst/></p:bgPr></p:bg>'
        '<p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        f"<p:grpSpPr/>{shapes}</p:spTree></p:cSld>"
        '<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>'
        "</p:sld>"
    )


def _slide_rels_xml(notes_index: int | None) -> str:
    rels = [
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>'
    ]
    if notes_index is not None:
        rels.append(
            f'<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesSlide" Target="../notesSlides/notesSlide{notes_index}.xml"/>'
        )
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<Relationships xmlns="{_NS_REL}">' + "".join(rels) + "</Relationships>"
    )


def _notes_slide_xml(notes: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<p:notes xmlns:a="{_NS_A}" xmlns:r="{_NS_R}" xmlns:p="{_NS_P}">'
        '<p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        "<p:grpSpPr/>"
        + _textbox_shape(2, 685800, 914400, 5486400, 6858000, [(notes, 14, "334155", False)])
        + "</p:spTree></p:cSld></p:notes>"
    )


def _notes_slide_rels_xml(slide_index: int) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<Relationships xmlns="{_NS_REL}">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesMaster" Target="../notesMasters/notesMaster1.xml"/>'
        f'<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="../slides/slide{slide_index}.xml"/>'
        "</Relationships>"
    )


def build_pptx_bytes(deck: dict[str, Any]) -> bytes:
    """Build a valid OpenXML `.pptx` byte payload purely using Python stdlib."""
    slides: list[dict[str, Any]] = list(deck.get("slides") or [])
    if not slides:
        raise ValueError("Slide deck must contain at least one slide")
    title = str(deck.get("topic") or "Nexus Presentation")
    author = str(deck.get("author") or "Nexus Agent OS")
    notes_indices = [i for i, s in enumerate(slides, 1) if str(s.get("notes", "")).strip()]
    has_notes = bool(notes_indices)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", _content_types_xml(len(slides), notes_indices))
        zf.writestr("_rels/.rels", _root_rels_xml())
        zf.writestr("docProps/core.xml", _core_props_xml(title, author))
        zf.writestr("docProps/app.xml", _app_props_xml(len(slides)))
        zf.writestr("ppt/presentation.xml", _presentation_xml(len(slides), has_notes))
        zf.writestr("ppt/_rels/presentation.xml.rels", _presentation_rels_xml(len(slides), has_notes))
        zf.writestr(
            "ppt/presProps.xml",
            f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><p:presentationPr xmlns:a="{_NS_A}" xmlns:r="{_NS_R}" xmlns:p="{_NS_P}"/>',
        )
        zf.writestr(
            "ppt/viewProps.xml",
            f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><p:viewPr xmlns:a="{_NS_A}" xmlns:r="{_NS_R}" xmlns:p="{_NS_P}"/>',
        )
        zf.writestr(
            "ppt/tableStyles.xml",
            f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><a:tblStyleLst xmlns:a="{_NS_A}" def="{{5C22544A-7EE6-4342-B048-85BDC9FD1C3A}}"/>',
        )
        zf.writestr("ppt/theme/theme1.xml", _theme_xml())
        zf.writestr("ppt/slideMasters/slideMaster1.xml", _slide_master_xml())
        zf.writestr("ppt/slideMasters/_rels/slideMaster1.xml.rels", _slide_master_rels_xml())
        zf.writestr("ppt/slideLayouts/slideLayout1.xml", _slide_layout_xml())
        zf.writestr("ppt/slideLayouts/_rels/slideLayout1.xml.rels", _slide_layout_rels_xml())
        if has_notes:
            zf.writestr("ppt/notesMasters/notesMaster1.xml", _notes_master_xml())
            zf.writestr("ppt/notesMasters/_rels/notesMaster1.xml.rels", _notes_master_rels_xml())
        for i, s in enumerate(slides, 1):
            zf.writestr(f"ppt/slides/slide{i}.xml", _slide_xml(s, i, len(slides)))
            n_idx = i if i in notes_indices else None
            zf.writestr(f"ppt/slides/_rels/slide{i}.xml.rels", _slide_rels_xml(n_idx))
            if n_idx is not None:
                zf.writestr(f"ppt/notesSlides/notesSlide{i}.xml", _notes_slide_xml(str(s["notes"])))
                zf.writestr(f"ppt/notesSlides/_rels/notesSlide{i}.xml.rels", _notes_slide_rels_xml(i))
    return buf.getvalue()


def export_pptx(deck: dict[str, Any], output_path: str | Path) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(build_pptx_bytes(deck))
    return out


def validate_pptx_archive(data: bytes) -> dict[str, Any]:
    """Validate ZIP structure, XML well-formedness, required parts, and all relationship targets."""
    errors: list[str] = []
    with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            errors.append(f"Corrupt zip member: {bad}")
        names = set(zf.namelist())
        required = {
            "[Content_Types].xml",
            "_rels/.rels",
            "ppt/presentation.xml",
            "ppt/_rels/presentation.xml.rels",
            "ppt/slideMasters/slideMaster1.xml",
            "ppt/slideLayouts/slideLayout1.xml",
            "ppt/theme/theme1.xml",
        }
        missing = sorted(required - names)
        if missing:
            errors.append(f"Missing required parts: {missing}")

        xml_count = 0
        rels_checked = 0
        for name in sorted(names):
            if name.endswith((".xml", ".rels")):
                xml_count += 1
                try:
                    root = ET.fromstring(zf.read(name))
                except ET.ParseError as exc:
                    errors.append(f"XML parse error in {name}: {exc}")
                    continue
                if name.endswith(".rels"):
                    base_dir = "" if name == "_rels/.rels" else posixpath.dirname(posixpath.dirname(name))
                    for rel in root:
                        target = rel.attrib.get("Target", "")
                        if not target or rel.attrib.get("TargetMode") == "External":
                            continue
                        resolved = posixpath.normpath(posixpath.join(base_dir, target)) if base_dir else posixpath.normpath(target)
                        resolved = resolved.lstrip("/")
                        rels_checked += 1
                        if resolved not in names:
                            errors.append(f"Broken relationship in {name}: {target} -> {resolved}")

        slides = [n for n in names if n.startswith("ppt/slides/slide") and n.endswith(".xml")]
        notes = [n for n in names if n.startswith("ppt/notesSlides/notesSlide") and n.endswith(".xml")]
        return {
            "valid": not errors,
            "errors": errors,
            "part_count": len(names),
            "xml_parts_parsed": xml_count,
            "relationships_checked": rels_checked,
            "slide_count": len(slides),
            "notes_count": len(notes),
            "size_bytes": len(data),
        }
