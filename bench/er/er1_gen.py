"""ER-1 virtual engine room generator. Writes er1.scene.json next to this file and prints layout checks.
x aft->fwd, y stbd->port, z floor plates->deckhead, mm. A box is (x0, y0, z0, Lx, Wy, Hz).
Virtual: a tug engine room assembled from catalogue part sizes. Not a real ship.
The coordinates are design input (the equipment and tray layout), not paths. They are constants written
into this file (2026-09-26), and nothing computes them at run time. The kernel's
BuildScene command turns the scene file into a .obrussa; it never produces a path.
Usage: python bench/er/er1_gen.py [out.json]. A run must print no WARN line."""
import json, math, os, sys

L, B, H = 11000, 10000, 4300
ZP = 4000          # power tier tray centre
ZS = 3100          # signal tier tray centre
TH = 100           # tray corridor depth (50 mm rail + cable layer)
GLAND = 50         # port offset from the face

SRC = {
    "damen3212": ("Damen ASD Tug 3212 product sheet: 32.70 x 12.82 x 5.35 m, 2x Cat 3516C, 2x Cat C4.4 107 kVA",
                  "https://medialibrary.damen.com/m/7e9a03d1101991f8/original/product-sheet-asd-tug-3212.pdf"),
    "cat3516c": ("Cat 3516C marine propulsion engine, LEHM0065-00: 3191.8 x 2283.8 x 2224.5 mm, 9600 kg",
                 "https://s7d2.scene7.com/is/content/Caterpillar/LEHM0065-00"),
    "catc44": ("Cat C4.4 marine generator set 86 ekW / 107 kVA 50 Hz, LEHM5095-03: open 1589 x 724 x 1132 mm",
               "https://s7d2.scene7.com/is/content/Caterpillar/LEHM5095-03"),
    "ts8": ("Rittal TS 8806.500 enclosure: 800 W x 2000 H x 600 D mm",
            "https://www.rittal.com/com-en/products/PG0002SCHRANK1/PG0026SCHRANK1/PG0030SCHRANK1/PRO0033?variantId=8806500"),
    "azcue": ("Azcue CA self-priming centrifugal pumps, 2900 rpm catalogue (distributor-hosted)",
              "https://www.northridgepumps.com/upload/pdfs/Azcue-CA-Self-Priming-Centrifugal-Pump-English.pdf"),
    "sauer": ("Sauer Mistral WP22L 30 bar air compressor: 855 x 600 x 630 mm",
              "https://www.sauercompressors.com/applications/commercial-shipping/mistral-series"),
    "rfou": ("Prysmian/Draka NEK 606 catalogue, RFOU 0.6/1 kV and RFOU(c) 250 V outer diameters (distributor-hosted)",
             "https://www.powerandcables.com/wp-content/uploads/2017/02/Prysmian-Draka-Cables-BFOU-RFOU-NEK606-Offshore-Cables.pdf"),
    "dnv_bend": ("DNV Rules for Ships Pt.4 Ch.8 (July 2013) Sec.10 Table C1, bend radius per IEC 60092-352: "
                 "braid-screened 6D, collective-tape screened 8D",
                 "https://rules.dnv.com/docs/pdf/dnvpm/rulesship/2013-07/ts408.pdf"),
    "mib303": ("Alfa Laval MIB 303 separator, module version: 610 x 510 x 1020 mm, 68 kg, 700 W 230 V",
               "https://www.alfalaval.com/globalassets/documents/products/separation/centrifugal-separators/disc-stack-separators/mib300-emd00056en_lowres.pdf"),
    "tmt_hpu": ("TMT deck hydraulic power unit NSS-055, 22 kW: 1300 x 1000 x 1000 mm. Stand-in: no thruster maker "
                "publishes a steering unit, and on some Z-drives the steering pumps sit on the thruster (rental listing)",
                "https://www.tmtrov.com/subsea-tooling/deck-hydraulic-power-unit/"),
    "hotstart": ("Hotstart CSM 12 kW engine heater, 400 V 3-phase 17.8 A: 493 x 242 x 434 mm (12 kW for 75-100 L; 3516C is 78 L)",
                 "https://www.hotstart.com/assets/Data-Sheets/Hotstart-Data-Sheet-CSM-Engine-Heater-EN.pdf"),
    "sili": ("SILI ZYGW0.2/0.4 hydrophore, 200 L, 2x 1.5 kW pumps: 1100 x 715 x 1450 mm (width = 325 + 390 printed)",
             "http://silipump.com/wp-content/uploads/2015/09/V-3-ZYG-hydrophore-unit-catalogueSILI-PUMP.pdf"),
    "cs500": ("Victor Marine CS500 oily water separator 0.5 m3/h: 944 x 651 x 1473 mm, 1.55 kW with heater",
              "https://victormarine.com/wp-content/uploads/2024/08/CS500-Datasheet.pdf"),
    "hamann": ("Hamann HL-CONT Compact 0125 sewage plant, about 16 persons (smallest size): layout A 800 x 500 x 900 mm",
               "https://www.hamannag.com/sewage-treatment-plants/hl-cont-compact/"),
    "skylla": ("Victron Skylla-TG 24/100 battery charger: 365 H x 250 W x 257 D mm, 230 V AC input",
               "https://www.victronenergy.com/upload/documents/Datasheet-Skylla-Charger-EN.pdf"),
    "eae": ("EAE KMA-M marine ladder tray: widths 100-750 mm in 50 mm steps, side rails 40/50 mm",
            "https://www.eaeelectric.com/storage/en/brochures/marine-type-cable-tray-sytems.pdf"),
}

# Cable specs. od = catalogue nominal, r_min = IEC 60092-352 factor x od. Size per load is an assumption.
SPECS = {
    "P70": {"od_mm": 39, "r_min_mm": 234, "sys": "lv_power", "solver": "cable",
            "cable": "RFOU 0.6/1 kV 3x70 mm2", "od_src": "rfou", "bend": "6D braided", "bend_src": "dnv_bend"},
    "P16": {"od_mm": 22.5, "r_min_mm": 135, "sys": "lv_power", "solver": "cable",
            "cable": "RFOU 0.6/1 kV 3x16 mm2", "od_src": "rfou", "bend": "6D braided", "bend_src": "dnv_bend"},
    "P6": {"od_mm": 17.5, "r_min_mm": 105, "sys": "lv_power", "solver": "cable",
           "cable": "RFOU 0.6/1 kV 3x6 mm2", "od_src": "rfou", "bend": "6D braided", "bend_src": "dnv_bend"},
    "P2": {"od_mm": 14.5, "r_min_mm": 87, "sys": "lv_power", "solver": "cable",
           "cable": "RFOU 0.6/1 kV 3x2.5 mm2", "od_src": "rfou", "bend": "6D braided", "bend_src": "dnv_bend"},
    "S": {"od_mm": 13, "r_min_mm": 104, "sys": "lv_signal", "solver": "cable",
          "cable": "RFOU(c) 250 V 2x2x0.75 mm2", "od_src": "rfou", "bend": "8D collective screen", "bend_src": "dnv_bend"},
}

EQUIP = [  # name, box, role, model, source (None = assumed size)
    ("ME1", (1600, 1558, 300, 3192, 2284, 2225), "main engine stbd", "Cat 3516C", "cat3516c"),
    ("ME2", (1600, 6158, 300, 3192, 2284, 2225), "main engine port", "Cat 3516C", "cat3516c"),
    ("SH1", (0, 2550, 750, 1600, 300, 300), "drive shaft stbd", None, None),
    ("SH2", (0, 7150, 750, 1600, 300, 300), "drive shaft port", None, None),
    ("DG1", (6000, 450, 0, 1589, 724, 1132), "generator set stbd", "Cat C4.4 107 kVA open", "catc44"),
    ("DG2", (6000, 8826, 0, 1589, 724, 1132), "generator set port", "Cat C4.4 107 kVA open", "catc44"),
    ("MSB", (9400, 3000, 0, 600, 4000, 2000), "main switchboard, 5 bays", "5x Rittal TS 8806.500", "ts8"),
    ("AMS", (9600, 8000, 0, 600, 800, 2000), "alarm and monitoring cabinet", "Rittal TS 8806.500", "ts8"),
    ("FGSP", (5800, 4000, 0, 1205, 470, 460), "fire and GS pump 15 kW", "Azcue CA-65/20A on base plate", "azcue"),
    ("BILP", (5800, 5750, 0, 400, 178, 207), "bilge pump 0.37 kW", "Azcue CA-32/0.5 monobloc", "azcue"),
    ("FOTP", (7700, 4050, 0, 465, 208, 265), "FO transfer pump 0.75 kW", "Azcue CA-40/1A monobloc", "azcue"),
    ("SEP", (7300, 5300, 0, 610, 510, 1020), "FO separator 0.7 kW", "Alfa Laval MIB 303 module", "mib303"),
    ("AC1", (400, 650, 0, 855, 600, 630), "starting air compressor 1", "Sauer WP22L", "sauer"),
    ("AC2", (400, 8750, 0, 855, 600, 630), "starting air compressor 2", "Sauer WP22L", "sauer"),
    ("HPU1", (300, 3700, 0, 1300, 1000, 1000), "Z-drive steering HPU 1, 22 kW", "TMT NSS-055 (stand-in)", "tmt_hpu"),
    ("HPU2", (300, 5300, 0, 1300, 1000, 1000), "Z-drive steering HPU 2, 22 kW", "TMT NSS-055 (stand-in)", "tmt_hpu"),
    ("PH1", (4000, 3950, 0, 493, 242, 434), "ME1 jacket-water preheater 12 kW", "Hotstart CSM3120A-5A0", "hotstart"),
    ("PH2", (4000, 5808, 0, 493, 242, 434), "ME2 jacket-water preheater 12 kW", "Hotstart CSM3120A-5A0", "hotstart"),
    ("HYD", (1800, 8635, 0, 1100, 715, 1450), "FW hydrophore 2x 1.5 kW", "SILI ZYGW0.2/0.4", "sili"),
    ("OWS", (3700, 8650, 0, 944, 651, 1473), "oily water separator 1.55 kW", "Victor Marine CS500", "cs500"),
    ("STP", (3000, 650, 0, 800, 500, 900), "sewage treatment", "Hamann HL-CONT Compact 0125, layout A", "hamann"),
    ("BCH", (10743, 1300, 1000, 257, 250, 365), "battery charger 24 V 100 A, bulkhead-mounted", "Victron Skylla-TG 24/100", "skylla"),
]
WALLS = [
    ("FLOOR", (0, 0, -100, L, B, 100)), ("DECKHEAD", (0, 0, H, L, B, 100)),
    ("BHD_AFT", (-100, 0, -100, 100, B, H + 200)), ("BHD_FWD", (L, 0, -100, 100, B, H + 200)),
    ("SHELL_S", (-100, -100, -100, L + 200, 100, H + 200)), ("SHELL_P", (-100, B, -100, L + 200, 100, H + 200)),
]

# Main trays (explicit). name, box, net
MAIN = [
    ("TP_S", (700, 700, ZP - 50, 9400, 600, TH), "p"),
    ("TP_P", (700, 8700, ZP - 50, 9400, 600, TH), "p"),
    ("TP_F", (9400, 700, ZP - 50, 600, 8600, TH), "p"),
    ("TP_M", (9400, 3000, 2450, 600, 3400, TH), "p"),
    ("R_MS", (9550, 3000, 2550, 300, 300, ZP - 50 - 2550), "p"),
    ("R_MP", (9550, 6100, 2550, 300, 300, ZP - 50 - 2550), "p"),
    ("TP_C1", (5300, 700, ZP - 50, 300, 5300, TH), "p"),
    ("TS_C", (600, 4850, ZS - 50, 8350, 300, TH), "s"),
    ("TS_A", (8650, 4850, ZS - 50, 300, 3700, TH), "s"),
]

# Terminals: name, equipment, face, (u, v) on the face, spec, network, via main tray (or None when the
# drop sits right under that tray's centreline), d_att override.
# face: '+x' etc. For +/-x faces (u, v) = (y, z); +/-y: (x, z); +z: (x, y).
TERM = [
    # generators
    ("DG1.G", "DG1", "+x", (1000, 900), "P70", "p", None),
    ("DG2.G", "DG2", "+x", (9000, 900), "P70", "p", None),
    ("DG1.C", "DG1", "+y", (6400, 800), "S", "s", "TS_C"),
    ("DG2.C", "DG2", "-y", (6400, 800), "S", "s", "TS_C"),
    # consumers, power
    ("FGSP.P", "FGSP", "-x", (4100, 300), "P6", "p", None),
    ("BILP.P", "BILP", "-x", (5839, 100), "P2", "p", None),
    ("FOTP.P", "FOTP", "-y", (7930, 150), "P2", "p", "TP_S"),
    ("SEP.P", "SEP", "+y", (7600, 700), "P2", "p", "TP_P"),
    ("AC1.P", "AC1", "+x", (1000, 400), "P6", "p", None),
    ("AC2.P", "AC2", "+x", (9000, 400), "P6", "p", None),
    ("HPU1.P", "HPU1", "+x", (4100, 700), "P16", "p", "TP_S"),
    ("HPU2.P", "HPU2", "+x", (5950, 700), "P16", "p", "TP_P"),
    ("PH1.P", "PH1", "+x", (4071, 300), "P6", "p", "TP_S"),
    ("PH2.P", "PH2", "+x", (5929, 300), "P6", "p", "TP_P"),
    ("HYD.P", "HYD", "+x", (9000, 700), "P2", "p", None),
    ("OWS.P", "OWS", "+x", (9000, 800), "P2", "p", None),
    ("STP.P", "STP", "+x", (1000, 600), "P2", "p", None),
    ("BCH.P", "BCH", "-x", (1425, 1100), "P2", "p", "TP_F"),
    # consumers, signal
    ("FGSP.S", "FGSP", "+y", (6200, 350), "S", "s", None, 480),
    ("SEP.S", "SEP", "-y", (7500, 900), "S", "s", None, 250),
    ("HPU1.S", "HPU1", "+y", (800, 800), "S", "s", None, 250),
    ("HPU2.S", "HPU2", "-y", (800, 600), "S", "s", None, 250),
    ("ME1.S", "ME1", "+y", (3300, 1500), "S", "s", "TS_C"),
    ("ME2.S", "ME2", "-y", (3300, 1500), "S", "s", "TS_C"),
]
# MSB and AMS entries sit on explicit trays, no generated drop.
MSB_P = ["MSB.G1", "MSB.G2"] + [f"MSB.F{i}" for i in range(1, 15)]
EXTRA_TRAYS = [
    # MSB signal: drop off the port-end face, branch aft to TS_A
    ("S_MSBD", (9550, 7200, 1300, 300, 300, ZS - 50 - 1300), "s"),
    ("S_MSBB", (8650, 7250, ZS - 50, 1200, 200, TH), "s"),
    # AMS signal: drop off the aft face, branch aft to TS_A
    ("S_AMSD", (9100, 8250, 1200, 300, 300, ZS - 50 - 1200), "s"),
    ("S_AMSB", (8650, 8300, ZS - 50, 750, 200, TH), "s"),
]

CABLES = [  # tag, a, b, spec
    ("G1", "DG1.G", "MSB.G1", "P70"), ("G2", "DG2.G", "MSB.G2", "P70"),
    ("F1", "MSB.F1", "FGSP.P", "P6"), ("F2", "MSB.F2", "BILP.P", "P2"),
    ("F3", "MSB.F3", "FOTP.P", "P2"), ("F4", "MSB.F4", "SEP.P", "P2"),
    ("F5", "MSB.F5", "AC1.P", "P6"), ("F6", "MSB.F6", "AC2.P", "P6"),
    ("F7", "MSB.F7", "HPU1.P", "P16"), ("F8", "MSB.F8", "HPU2.P", "P16"),
    ("F9", "MSB.F9", "PH1.P", "P6"), ("F10", "MSB.F10", "PH2.P", "P6"),
    ("F11", "MSB.F11", "HYD.P", "P2"), ("F12", "MSB.F12", "OWS.P", "P2"),
    ("F13", "MSB.F13", "STP.P", "P2"), ("F14", "MSB.F14", "BCH.P", "P2"),
    ("C1", "DG1.C", "MSB.S1", "S"), ("C2", "DG2.C", "MSB.S2", "S"),
    ("C3", "AMS.S1", "MSB.S3", "S"), ("C4", "ME1.S", "AMS.S2", "S"),
    ("C5", "ME2.S", "AMS.S3", "S"), ("C6", "HPU1.S", "AMS.S4", "S"),
    ("C7", "HPU2.S", "AMS.S5", "S"), ("C8", "SEP.S", "AMS.S6", "S"),
    ("C9", "FGSP.S", "AMS.S7", "S"),
]

ASSUME = [
    "Room 11.0 x 10.0 x 4.3 m (x, y, z), clear between wing tanks and from floor plates to deckhead, "
    "sized to the Damen ASD 3212 (beam 12.82 m, depth 5.35 m). Assumed.",
    "Layout, seating heights, terminal positions and the cable list are the author's. Assumed.",
    "Cable size per load is the author's choice; only OD and bend radius come from sources.",
    "Tray corridors are ladder widths (600, 300, 200 mm) from the EAE range, 100 mm deep "
    "(50 mm rail plus one cable layer). Power tier centre 4000 mm, signal tier 3100 mm.",
    "Rules are marine.v1 unchanged. It is stricter than the DNV guidance found: power/signal 500 mm "
    "(DNV-OS-D201 accepts 50 mm on a tray), support spacing 400 mm (DNV Table C3 350-450 mm, up to 3x "
    "on horizontal trays). A DNV-derived pack needs the user's decision.",
    "Equipment with source null (the two drive-shaft boxes) has an assumed size.",
    "MSB bay count (5 x 800 mm) and the charger on the forward bulkhead are the author's.",
]


def box_of(name):
    for n, b, *_ in EQUIP + WALLS:
        if n == name:
            return b
    raise KeyError(name)


def face_point(eq, face, uv):
    x0, y0, z0, lx, wy, hz = box_of(eq)
    ax = {"+x": (1, 0, 0), "-x": (-1, 0, 0), "+y": (0, 1, 0), "-y": (0, -1, 0), "+z": (0, 0, 1)}[face]
    if face[1] == "x":
        p = [x0 + (lx if face[0] == "+" else 0), uv[0], uv[1]]
        inside = y0 < uv[0] < y0 + wy and z0 < uv[1] < z0 + hz
    elif face[1] == "y":
        p = [uv[0], y0 + (wy if face[0] == "+" else 0), uv[1]]
        inside = x0 < uv[0] < x0 + lx and z0 < uv[1] < z0 + hz
    else:
        p = [uv[0], uv[1], z0 + hz]
        inside = x0 < uv[0] < x0 + lx and y0 < uv[1] < y0 + wy
    p = [p[i] + ax[i] * GLAND for i in range(3)]
    return p, ax, inside


def aabb(b):
    x0, y0, z0, lx, wy, hz = b
    return (x0, y0, z0), (x0 + lx, y0 + wy, z0 + hz)


def box_dist(a, b):
    (a0, a1), (b0, b1) = aabb(a), aabb(b)
    d = [max(0, b0[i] - a1[i], a0[i] - b1[i]) for i in range(3)]
    return math.sqrt(sum(x * x for x in d))


def overlap(a, b, tol=0.5):
    (a0, a1), (b0, b1) = aabb(a), aabb(b)
    return all(a0[i] < b1[i] + tol and b0[i] < a1[i] + tol for i in range(3))


def seg_box_dist(p, q, b, n=40):
    return min(box_dist((p[0] + (q[0] - p[0]) * t / n, p[1] + (q[1] - p[1]) * t / n,
                         p[2] + (q[2] - p[2]) * t / n, 0, 0, 0), b) for t in range(n + 1))


def build():
    trays = [(n, b, net) for n, b, net in MAIN] + list(EXTRA_TRAYS)
    main = {n: (b, net) for n, b, net in MAIN}
    ports, stubs, warn = [], [], []
    for t in TERM:
        name, eq, face, uv, spec, net, via = t[:7]
        sp = SPECS[spec]
        p, ax, inside = face_point(eq, face, uv)
        if not inside:
            warn.append(f"{name}: terminal off the {face} face of {eq}")
        need = sp["r_min_mm"] + 2 * sp["od_mm"] + 50
        d_att = t[7] if len(t) > 7 else max(300, need)
        if d_att < need - 50 + 1:
            warn.append(f"{name}: d_att {d_att} < r+2od {need - 50}")
        if d_att > 550 + sp["r_min_mm"]:
            warn.append(f"{name}: d_att {d_att} > clip reach {550 + sp['r_min_mm']}")
        c = [p[i] + ax[i] * d_att for i in range(3)]
        top = (ZP if net == "p" else ZS) - TH / 2
        zb = max(0, p[2] - 200)
        drop = (c[0] - 150, c[1] - 150, zb, 300, 300, top - zb)
        if top - zb < 900:
            drop = (c[0] - 100, c[1] - 100, zb, 200, 200, top - zb)
            if top - zb < 600:
                warn.append(f"{name}: drop {top - zb:.0f} too short")
        trays.append((f"D_{name}", drop, net))
        if via:
            mb, _ = main[via]
            (m0, m1) = aabb(mb)
            w = 300
            if mb[3] > mb[4]:  # main along x: branch along y at x = c.x
                yc = (m0[1] + m1[1]) / 2
                y_lo, y_hi = min(yc - w / 2, c[1] - w / 2), max(yc + w / 2, c[1] + w / 2)
                br = (c[0] - w / 2, y_lo, top, w, y_hi - y_lo, TH)
            else:  # main along y: branch along x at y = c.y
                xc = (m0[0] + m1[0]) / 2
                x_lo, x_hi = min(xc - w / 2, c[0] - w / 2), max(xc + w / 2, c[0] + w / 2)
                br = (x_lo, c[1] - w / 2, top, x_hi - x_lo, w, TH)
            if max(br[3], br[4]) < 3 * w:
                warn.append(f"{name}: branch {max(br[3], br[4]):.0f} < {3 * w}")
            trays.append((f"B_{name}", br, net))
            span = abs((c[1] - (m0[1] + m1[1]) / 2) if mb[3] > mb[4] else (c[0] - (m0[0] + m1[0]) / 2))
            if span < 2 * sp["r_min_mm"] + 50:
                warn.append(f"{name}: branch run {span:.0f} < 2r {2 * sp['r_min_mm']}")
        ports.append({"name": name, "spec": spec, "p": p, "ax": list(ax), "net": net})
        stubs.append((name, p, c, net, sp["od_mm"]))
    # MSB top: power glands on the TP_M centreline, pointing up; signal glands on the port-end face.
    mx0, my0, mz0, mlx, mwy, mhz = box_of("MSB")
    for i, n in enumerate(MSB_P):
        y = 3750 + 110 * i
        ports.append({"name": n, "spec": None, "p": [mx0 + mlx / 2, y, mz0 + mhz + GLAND], "ax": [0, 0, 1], "net": "p"})
    for i in range(3):
        p, ax, inside = face_point("MSB", "+y", (mx0 + mlx / 2, 1500 + 150 * i))
        ports.append({"name": f"MSB.S{i + 1}", "spec": None, "p": p, "ax": list(ax), "net": "s"})
    for i in range(7):
        p, ax, inside = face_point("AMS", "-x", (8400, 1400 + 80 * i))
        ports.append({"name": f"AMS.S{i + 1}", "spec": None, "p": p, "ax": list(ax), "net": "s"})
    return trays, ports, stubs, warn


def checks(trays, ports, stubs, warn):
    boxes = [(n, b) for n, b, *_ in EQUIP] + WALLS
    for n, b, net in trays:
        lng = max(b[3:]); mid = sorted(b[3:])[1]
        if lng < 3 * mid:
            warn.append(f"tray {n}: long {lng:.0f} < 3*mid {mid:.0f} (no axis)")
        for en, eb in boxes:
            if en in ("FLOOR",) and b[2] >= 0:
                continue
            if overlap(b, eb, -0.5):
                warn.append(f"tray {n} overlaps {en}")
    for i, (n1, b1, *_) in enumerate(EQUIP):
        for n2, b2, *_ in EQUIP[i + 1:]:
            if overlap(b1, b2, -0.5):
                warn.append(f"equipment {n1} overlaps {n2}")
    P = [(n, b) for n, b, net in trays if net == "p"]
    S = [(n, b) for n, b, net in trays if net == "s"]
    for pn, pb in P:
        for sn, sb in S:
            d = box_dist(pb, sb)
            if d < 520:
                warn.append(f"SEP tray {pn}~{sn} {d:.0f}")
    for n, p, c, net, od in stubs:
        other = S if net == "p" else P
        for tn, tb in other:
            d = seg_box_dist(p, c, tb)
            if d < 530:
                warn.append(f"SEP stub {n}~{tn} {d:.0f}")
    for i, (n1, p1, c1, net1, _) in enumerate(stubs):
        for n2, p2, c2, net2, _ in stubs[i + 1:]:
            if net1 != net2:
                d = min(seg_box_dist(p1, c1, (p2[0], p2[1], p2[2], 0, 0, 0)), seg_box_dist(p2, c2, (p1[0], p1[1], p1[2], 0, 0, 0)))
                if d < 530:
                    warn.append(f"SEP stubs {n1}~{n2} {d:.0f}")
    for i, (n1, b1, net1) in enumerate(trays):
        for n2, b2, net2 in trays[i + 1:]:
            if overlap(b1, b2) and net1 != net2:
                warn.append(f"contact across nets {n1}~{n2}")
    for pt in ports:
        for en, eb in boxes:
            if box_dist((*pt["p"], 0, 0, 0), eb) < 1:
                warn.append(f"port {pt['name']} inside {en}")
    return warn


def main():
    trays, ports, stubs, warn = build()
    warn = checks(trays, ports, stubs, warn)
    pmap = {p["name"]: p for p in ports}
    for tag, a, b, spec in CABLES:
        for e in (a, b):
            if e not in pmap:
                warn.append(f"cable {tag}: no port {e}")
            elif pmap[e]["spec"] not in (None, spec):
                warn.append(f"cable {tag}: port {e} spec {pmap[e]['spec']} != {spec}")
    print(f"equip {len(EQUIP)} walls {len(WALLS)} trays {len(trays)} ports {len(ports)} cables {len(CABLES)}")
    for w in warn:
        print("WARN", w)
    scene = {"format": "obrussa-scene", "version": 1, "kind": "er1", "virtual": True, "units": "mm",
             "frame": "x aft->fwd, y stbd->port, z floor plates->deckhead; box = min corner 'at' + 'size'",
             "pack": "marine.v1", "assumptions": ASSUME,
             "sources": {k: {"what": v[0], "url": v[1]} for k, v in SRC.items()},
             "boxes": [], "specs": [dict(name=k, **v) for k, v in SPECS.items()], "ports": [], "cables": []}
    for n, b, role, model, src in EQUIP:
        scene["boxes"].append({"name": n, "at": list(b[:3]), "size": list(b[3:]), "role": role,
                               "model": model, "src": src})
    for n, b in WALLS:
        scene["boxes"].append({"name": n, "at": list(b[:3]), "size": list(b[3:]), "role": "hull"})
    for n, b, net in trays:
        scene["boxes"].append({"name": n, "at": [round(v, 1) for v in b[:3]], "size": [round(v, 1) for v in b[3:]],
                               "tray": True, "net": "power" if net == "p" else "signal"})
    for tag, a, b, spec in CABLES:  # ports in cable order, A then B
        for e in (a, b):
            p = pmap[e]
            scene["ports"].append({"name": e, "spec": spec, "p": [round(v, 1) for v in p["p"]], "ax": p["ax"]})
        scene["cables"].append({"tag": tag, "a": a, "b": b, "spec": spec})
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "er1.scene.json")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(scene, f, indent=1, ensure_ascii=True)
        f.write("\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
