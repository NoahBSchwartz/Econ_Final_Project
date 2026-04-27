"""
Fetch historical statistics from the World Bank API.
Run once with: python3 fetch_questions.py
Saves: wb_questions_raw.json
"""
from __future__ import annotations
import json, time
import requests
from pathlib import Path

ROOT = Path(__file__).resolve().parent

INDICATORS: dict[str, dict] = {
    "SP.DYN.IMRT.IN": {
        "name": "infant mortality rate",
        "unit": "deaths per 1,000 live births",
        "question": "What was the infant mortality rate in {country} in {year}, in deaths per 1,000 live births?",
        "bounds": (0, 300),
    },
    "SP.DYN.TFRT.IN": {
        "name": "total fertility rate",
        "unit": "births per woman",
        "question": "What was the total fertility rate in {country} in {year}, in births per woman?",
        "bounds": (0, 12),
    },
    "NY.GDP.PCAP.KD": {
        "name": "GDP per capita (constant 2015 USD)",
        "unit": "constant 2015 USD",
        "question": "What was the GDP per capita in {country} in {year}, in constant 2015 US dollars?",
        "bounds": (0, 1e7),
    },
    "EG.ELC.ACCS.ZS": {
        "name": "access to electricity",
        "unit": "percent of population",
        "question": "What percentage of {country}'s population had access to electricity in {year}?",
        "bounds": (0, 100),
    },
    "EN.ATM.CO2E.PC": {
        "name": "CO2 emissions per capita",
        "unit": "metric tons per capita",
        "question": "How many metric tons of CO2 per capita did {country} emit in {year}?",
        "bounds": (0, 50),
    },
}

COUNTRIES: dict[str, str] = {
    "PE": "Peru",      "BD": "Bangladesh", "TH": "Thailand",  "NG": "Nigeria",
    "KE": "Kenya",     "VN": "Vietnam",    "ET": "Ethiopia",   "GH": "Ghana",
    "TZ": "Tanzania",  "MA": "Morocco",    "EC": "Ecuador",    "BO": "Bolivia",
    "KH": "Cambodia",  "NP": "Nepal",      "LK": "Sri Lanka",  "TN": "Tunisia",
    "PY": "Paraguay",  "UG": "Uganda",     "ZM": "Zambia",     "HN": "Honduras",
}

YEARS = [1980, 1985, 1990, 1995, 2000]


def fetch_value(iso: str, indicator: str, year: int) -> float | None:
    url = (
        f"https://api.worldbank.org/v2/country/{iso}/indicator/{indicator}"
        f"?date={year}&format=json&per_page=1"
    )
    r = requests.get(url, timeout=15)
    r.raise_for_status()
    data = r.json()
    if data[1] and data[1][0]["value"] is not None:
        return float(data[1][0]["value"])
    return None


def main() -> None:
    questions = []
    combos = [(iso, ind, yr) for iso in COUNTRIES for ind in INDICATORS for yr in YEARS]
    print(f"Fetching {len(combos)} combinations...")

    for i, (iso, ind_code, year) in enumerate(combos, 1):
        country = COUNTRIES[iso]
        ind = INDICATORS[ind_code]
        try:
            val = fetch_value(iso, ind_code, year)
            if val is not None and val > 0:
                questions.append({
                    "id": f"{iso}_{ind_code[:8]}_{year}",
                    "country": country,
                    "iso2": iso,
                    "year": year,
                    "indicator_code": ind_code,
                    "indicator_name": ind["name"],
                    "question": ind["question"].format(country=country, year=year),
                    "unit": ind["unit"],
                    "bounds": ind["bounds"],
                    "answer": round(val, 6),
                })
                print(f"[{i}/{len(combos)}] {country} {ind['name']} {year}: {val:.3f}")
            else:
                print(f"[{i}/{len(combos)}] {country} {ind['name']} {year}: no data")
        except Exception as e:
            print(f"[{i}/{len(combos)}] {country} {ind['name']} {year}: ERROR {e}")
        time.sleep(0.25)

    out = ROOT / "wb_questions_raw.json"
    with out.open("w") as f:
        json.dump(questions, f, indent=2)
    print(f"\nSaved {len(questions)} questions → {out}")


if __name__ == "__main__":
    main()
