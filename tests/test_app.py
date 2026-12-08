"""Tests headless de l'interface SCADA, des règles terminologiques et du synoptique SVG."""

import ast
import re
import xml.etree.ElementTree as ET

from streamlit.testing.v1 import AppTest

import app as sg_app
import config
from simulator import SCENARIOS, SmartGridSimulator

APP_PATH = str(config.BASE_DIR / "app.py")

REQUIRED_TICK_KEYS = {
    "tick",
    "scenario_key",
    "scenario_label_fr",
    "incoming_rate_pps",
    "c1_packets_in",
    "c2_packets_in",
    "c3_packets_in",
    "snr_db",
    "pred_class",
    "pred_label_fr",
    "ai_confidence_pct",
    "ai_inference_ms",
    "qos_active",
    "edge_filter_active",
    "failover_active",
    "classic_c1_latency_ms",
    "classic_c1_pdr_tick_pct",
    "classic_c1_dropped_cumul",
    "classic_total_dropped",
    "classic_buffer_pct",
    "ai_c1_latency_ms",
    "ai_c1_pdr_tick_pct",
    "ai_buffer_pct",
    "packets_filtered_edge",
    "bandwidth_saved_pct",
    "c1_routed_4g",
    "mobile_cost_saved_pct",
}


def test_simulator_tick_contract_matches_app() -> None:
    sim = SmartGridSimulator(seed=config.RANDOM_SEED)
    for scenario_key in SCENARIOS:
        tick = sim.step(scenario_key)
        missing = REQUIRED_TICK_KEYS - set(tick.keys())
        assert not missing, f"Clés manquantes dans simulator.step({scenario_key}) : {missing}"


def test_terminology_and_no_section_numbering() -> None:
    with open(APP_PATH, "r", encoding="utf-8") as f:
        src = f.read()

    # 1. Zéro occurrence de "Intelligence Artificielle" (insensible à la casse)
    matches = re.findall(r"intelligence\s+artificielle", src, flags=re.IGNORECASE)
    assert not matches, f"Occurrences interdites trouvées : {matches}"

    # 2. Présence obligatoire de "Couche de Communication" et "Modèle IA"
    assert "Couche de Communication" in src
    assert "Modèle IA" in src

    # 3. Absence d'emojis décoratifs
    emojis = re.findall(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]", src)
    assert not emojis, f"Emojis trouvés dans app.py : {emojis}"

    # 4. Absence de numérotation ("01".."06") dans les appels à render_section_header
    tree = ast.parse(src)
    forbidden_nums = {"01", "02", "03", "04", "05", "06"}
    section_calls = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "render_section_header":
                section_calls += 1
                for arg in node.args[:2]:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                        assert arg.value not in forbidden_nums, (
                            f"Numérotation interdite trouvée : {arg.value}"
                        )
                        for num in forbidden_nums:
                            assert not arg.value.startswith(num), (
                                f"Préfixe numéroté interdit dans {arg.value!r}"
                            )
    assert section_calls >= 12, f"Attendu >= 12 appels à render_section_header sur les 4 onglets, trouvé {section_calls}"


def test_svg_topology_bounds_and_xml() -> None:
    sim = SmartGridSimulator(seed=config.RANDOM_SEED)
    captured_docs: list[str] = []
    captured_heights: list[int] = []
    orig_html = sg_app.components.html

    def _capture(doc: str, **kwargs: object) -> None:
        captured_docs.append(doc)
        captured_heights.append(int(kwargs.get("height", 0)))

    sg_app.components.html = _capture
    try:
        for sc in SCENARIOS:
            tick = sim.step(sc)
            sg_app.render_live_network_topology(tick, sc, transition_id=1, flash_active=True)
    finally:
        sg_app.components.html = orig_html

    assert len(captured_docs) == 4
    for doc, iframe_h in zip(captured_docs, captured_heights):
        match = re.search(r"(<svg[\s\S]*?</svg>)", doc)
        assert match, "Élément <svg> manquant."
        root = ET.fromstring(match.group(1))
        vb = [float(x) for x in root.attrib["viewBox"].split()]
        vb_h = vb[3]
        assert iframe_h >= vb_h + 30, f"Hauteur iframe ({iframe_h}) trop juste vs viewBox ({vb_h})"

        for elem in root.iter():
            tag = elem.tag.split("}")[-1]
            if tag == "rect" and "y" in elem.attrib and "height" in elem.attrib:
                bottom = float(elem.attrib["y"]) + float(elem.attrib["height"])
                assert bottom <= vb_h - 20.0, f"Rect dépasse la borne basse SVG : {bottom} > {vb_h - 20}"


def test_app_boots_cleanly_with_four_tabs() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at.exception, f"Exception au démarrage : {at.exception}"
    assert not at.error, f"Erreur affichée au démarrage : {at.error}"
    assert len(at.tabs) == 4
    assert len(at.session_state["history"]) == 5
    assert at.session_state["scenario"] == "S1_Normal"


def test_app_top_and_bottom_scenario_sync_and_burst() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at.exception

    for sc_key in ("S2_Congestion", "S3_Degradation_Lien", "S4_Attaque_DoS"):
        before_len = len(at.session_state["history"])
        at.button(key=f"top_sc_{sc_key}").click().run()
        assert not at.exception
        assert not at.error
        assert at.session_state["scenario"] == sc_key
        assert len(at.session_state["history"]) == before_len + 3
        assert at.session_state["history"][-1]["scenario_key"] == sc_key
        assert at.session_state["flash_active"] is True

    before_len = len(at.session_state["history"])
    at.button(key="bottom_sc_S2_Congestion").click().run()
    assert not at.exception
    assert at.session_state["scenario"] == "S2_Congestion"
    assert len(at.session_state["history"]) == before_len + 3

    at.button(key="bottom_btn_burst").click().run()
    assert not at.exception
    assert len(at.session_state["history"]) == before_len + 18
    assert at.session_state["history"][-1]["scenario_key"] == "S2_Congestion"


def test_app_step_and_reset_controls_both_bars() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    before_len = len(at.session_state["history"])

    at.button(key="top_btn_step").click().run()
    assert not at.exception
    assert len(at.session_state["history"]) == before_len + 1

    at.button(key="bottom_btn_step").click().run()
    assert not at.exception
    assert len(at.session_state["history"]) == before_len + 2

    at.button(key="bottom_btn_reset").click().run()
    assert not at.exception
    assert at.session_state["scenario"] == "S1_Normal"
    assert len(at.session_state["history"]) == 5
