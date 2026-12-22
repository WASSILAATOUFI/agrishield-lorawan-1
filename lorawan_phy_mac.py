import math
import random
import struct
import zlib
import numpy as np

# Configuration bande ISM EU868 (Maroc / Europe)
CHANNELS_MHZ = [868.1, 868.3, 868.5]
BANDWIDTH_HZ = 125000  # 125 kHz
THERMAL_NOISE_DBM = -174 + 10 * math.log10(BANDWIDTH_HZ) + 6  # ~ -117 dBm avec Noise Figure 6dB

# Capteurs agricoles déployés sur la ferme
SENSORS = [
    {"dev_addr": "26011A01", "name": "Capteur_Sol_Nord", "distance_km": 1.2, "sf": 7, "tx_power_dbm": 14},
    {"dev_addr": "26011A02", "name": "Capteur_Humidite_Sud", "distance_km": 2.4, "sf": 9, "tx_power_dbm": 14},
    {"dev_addr": "26011A03", "name": "Station_Meteo_Est", "distance_km": 3.5, "sf": 10, "tx_power_dbm": 14},
    {"dev_addr": "26011A04", "name": "Capteur_Irrigation_Ouest", "distance_km": 1.8, "sf": 8, "tx_power_dbm": 14},
]

# Seuils de sensibilité SNR par Spreading Factor (Spécification Semtech SX1276)
SF_SNR_LIMITS = {7: -7.5, 8: -10.0, 9: -12.5, 10: -15.0, 11: -17.5, 12: -20.0}


def log_distance_path_loss(distance_km, freq_mhz=868.1, n=2.9):
    """Modèle physique d'atténuation radio en milieu agricole (Log-Distance Path Loss)."""
    d_m = max(distance_km * 1000.0, 1.0)
    pl_d0 = 20 * math.log10(4 * math.pi * 1.0 * (freq_mhz * 1e6) / 3e8)
    shadowing = np.random.normal(0, 2.2)
    return pl_d0 + 10 * n * math.log10(d_m) + shadowing


def build_lorawan_phy_frame(dev_addr_hex, fcnt, temp_c, hum_pct):
    """Construit une vraie trame LoRaWAN Uplink (MHDR | DevAddr | FCtrl | FCnt | FPort | Payload | CRC32)."""
    mhdr = 0x40  # Unconfirmed Data Up
    dev_addr = bytes.fromhex(dev_addr_hex)
    fctrl = 0x00
    fport = 0x01
    app_payload = struct.pack(">hH", int(temp_c * 100), int(hum_pct * 100))
    mac_frame = struct.pack("<B", mhdr) + dev_addr + struct.pack("<BHB", fctrl, fcnt & 0xFFFF, fport) + app_payload
    crc = zlib.crc32(mac_frame) & 0xFFFFFFFF
    full_frame = mac_frame + struct.pack("<I", crc)
    return full_frame


def verify_and_decode_frame(rx_bytes):
    """La Gateway vérifie l'intégrité CRC32 et décode le payload si la trame n'est pas corrompue."""
    if len(rx_bytes) < 13:
        return False, "TRAME_TRONQUEE", None
    body = rx_bytes[:-4]
    rx_crc = struct.unpack("<I", rx_bytes[-4:])[0]
    calc_crc = zlib.crc32(body) & 0xFFFFFFFF
    if rx_crc != calc_crc:
        return False, "CRC_FAIL (Trame corrompue par interférence)", None
    temp_raw, hum_raw = struct.unpack(">hH", body[9:13])
    return True, "CRC_OK", {"temp_c": round(temp_raw / 100.0, 2), "hum_pct": round(hum_raw / 100.0, 2)}


def simulate_air_transmission(sensor, fcnt, jamming_active=False, jamming_type="none", jammer_power_dbm=20.0):
    """Simule la propagation radio physique, la collision avec un Jammer et le bit-flipping."""
    freq = random.choice(CHANNELS_MHZ)
    temp_c = round(np.random.normal(24.5, 2.5), 2)
    hum_pct = round(np.random.uniform(42.0, 68.0), 2)

    tx_frame = build_lorawan_phy_frame(sensor["dev_addr"], fcnt, temp_c, hum_pct)
    rx_frame = bytearray(tx_frame)

    pl = log_distance_path_loss(sensor["distance_km"], freq)
    signal_rx_dbm = sensor["tx_power_dbm"] - pl

    jammer_rx_dbm = -150.0
    jammer_hit = False

    if jamming_active:
        if jamming_type == "constant":
            jammer_hit = True
            jammer_rx_dbm = jammer_power_dbm - log_distance_path_loss(0.8, freq, n=2.5)
        elif jamming_type == "reactive":
            if random.random() < 0.85:
                jammer_hit = True
                jammer_rx_dbm = (jammer_power_dbm - 4.0) - log_distance_path_loss(1.1, freq, n=2.6)

    noise_mw = 10 ** (THERMAL_NOISE_DBM / 10.0)
    sig_mw = 10 ** (signal_rx_dbm / 10.0)
    jam_mw = (10 ** (jammer_rx_dbm / 10.0)) if jammer_hit else 0.0

    total_rssi_dbm = 10 * math.log10(sig_mw + jam_mw + noise_mw)
    sinr_db = 10 * math.log10(sig_mw / (jam_mw + noise_mw))

    snr_threshold = SF_SNR_LIMITS[sensor["sf"]]
    if sinr_db < snr_threshold:
        corruption_intensity = min(len(rx_frame), max(1, int((snr_threshold - sinr_db) / 2.0)))
        for _ in range(corruption_intensity):
            idx = random.randint(0, len(rx_frame) - 1)
            rx_frame[idx] ^= random.randint(1, 255)

    crc_ok, status_msg, decoded_data = verify_and_decode_frame(bytes(rx_frame))
    iat = np.random.normal(10.0, 0.35) if crc_ok else np.random.normal(24.0, 3.5)

    return {
        "sensor_name": sensor["name"],
        "dev_addr": sensor["dev_addr"],
        "freq_mhz": freq,
        "sf": f"SF{sensor['sf']}",
        "fcnt": fcnt,
        "tx_hex": tx_frame.hex().upper(),
        "rx_hex": bytes(rx_frame).hex().upper(),
        "rssi_dbm": round(total_rssi_dbm, 2),
        "snr_db": round(sinr_db, 2),
        "crc_ok": crc_ok,
        "status": status_msg,
        "decoded_payload": decoded_data,
        "iat": round(max(1.0, iat), 2),
        "is_jammed_ground_truth": int(jammer_hit)
    }
