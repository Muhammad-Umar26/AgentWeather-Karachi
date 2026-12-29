"""Alert Agent and Weather Report Agent wording: prompts, answer checks and template fallbacks."""
import json
from agentweather.config import CITY, TIMEZONE
from agentweather.features.aqi_calc import category

AUDIENCES = {"public": "the general public",
             "sensitive": "sensitive groups (children, older people, people with asthma or heart disease)",
             "outdoor": "outdoor workers"}

ADVICE = {
    "air_quality": ("Limit long outdoor activity.", "Stay indoors and keep medication to hand.",
                    "Wear a well-fitted mask and take breaks indoors."),
    "heat": ("Drink water and avoid the midday sun.", "Stay somewhere cool and check on each other.",
             "Rest in shade often and drink water every 20 minutes."),
    "cold": ("Dress warmly.", "Stay warm indoors.", "Wear layers and take warm breaks."),
    "rain": ("Carry rain protection and avoid flooded roads.", "Avoid unnecessary travel.",
             "Watch for slippery surfaces and stop work in flooding or lightning."),
    "humidity": ("Stay hydrated.", "Use fans or cooled rooms.", "Take extra rest and water breaks."),
    "heat_index": ("Avoid exertion in the afternoon.", "Stay in a cooled room.",
                   "Move heavy work to cooler hours."),
    "uv": ("Use sunscreen and shade around midday.", "Stay out of direct sun at midday.",
           "Wear a hat, long sleeves and sunscreen."),
    "wind": ("Secure loose objects.", "Stay indoors during strong gusts.",
             "Avoid work at height and secure equipment."),
}

SAFETY = ("You write weather safety messages for " + CITY + ", Pakistan. Use plain English. "
          "Use only the numbers given to you and never invent any. Times are local. "
          "Name an air-quality category only with the exact EPA category given to you.")


def describe(h):
    value = f"{h['value']} {h['unit']}"
    if h["hazard"] == "air_quality":   # named here so the LLM does not pick its own word
        value += f" (EPA category: {category(round(h['value']))})"
    return f"{h['hazard'].replace('_', ' ')} {h['level']}: {value} around {h['when']}"


def template_alerts(hazards):
    return {h["hazard"]: {audience: f"{describe(h)[0].upper()}{describe(h)[1:]}. {ADVICE[h['hazard']][i]}"
                          for i, audience in enumerate(AUDIENCES)} for h in hazards}


def parse_alerts(hazards):
    def parse(text):
        data = json.loads(text)
        out = {}
        for h in hazards:
            messages = data.get(h["hazard"]) if isinstance(data, dict) else None
            if not isinstance(messages, dict):
                raise ValueError(f"missing hazard {h['hazard']}")
            if any(not str(messages.get(a, "")).strip() for a in AUDIENCES):
                raise ValueError(f"missing audience for {h['hazard']}")
            out[h["hazard"]] = {a: str(messages[a]).strip() for a in AUDIENCES}
        return out
    return parse


def write_alerts(llm, hazards):
    """Returns ({hazard: {audience: message}}, generated_by)."""
    listing = "\n".join(f"- {h['hazard']}: {describe(h)} (rule: {h['rule_text']})" for h in hazards)
    who = "\n".join(f"- {key}: {text}" for key, text in AUDIENCES.items())
    user = (f"Hazards forecast for the next 24 hours:\n{listing}\n\nAudiences:\n{who}\n\n"
            "Return only JSON shaped like {\"<hazard>\": {\"public\": \"...\", \"sensitive\": \"...\", "
            "\"outdoor\": \"...\"}}, using the hazard names above. Each message: at most 2 sentences, "
            "saying what to expect, when, and what to do.")
    return llm.complete("alert_agent", SAFETY, user, template_alerts(hazards),
                        parse=parse_alerts(hazards), as_json=True)


def summarise(wide):
    """Compact facts about the next 24 hours, shared by the prompt and the template."""
    local = wide.tz_convert(TIMEZONE)
    lines = []
    for column, label, unit in [("temperature_c", "Temperature", "C"), ("humidity_pct", "Humidity", "%"),
                                ("wind_speed_kmh", "Wind speed", "km/h"), ("uv_index", "UV index", ""),
                                ("aqi", "Air quality index (US)", "")]:
        if column in local:
            s = local[column]
            line = f"{label}: {s.min():.0f} to {s.max():.0f} {unit}".rstrip() + f" (peak around {s.idxmax():%H:%M})"
            if column == "aqi":
                low, high = category(round(s.min())), category(round(s.max()))
                line += f", EPA category: {low}" + (f" to {high}" if high != low else "")
            lines.append(line)
    if "wind_dir_deg" in local:
        points = ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"]
        lines.append(f"Wind mostly from the {points[int((local['wind_dir_deg'].median() + 22.5) // 45) % 8]}")
    if "rain_prob" in local:
        total = f", expected total {local['precip_mm'].sum():.1f} mm" if "precip_mm" in local else ""
        lines.append(f"Highest chance of rain: {local['rain_prob'].max() * 100:.0f}%{total}")
    return lines


def write_report(llm, wide, hazards):
    facts = "\n".join(summarise(wide))
    warnings = "\n".join(describe(h) for h in hazards) or "none"
    template = (f"{CITY} weather: the next 24 hours\n\n" + "\n".join(summarise(wide))
                + f"\n\nActive hazards: {warnings}")
    user = (f"Forecast for the next 24 hours:\n{facts}\n\nActive hazards:\n{warnings}\n\n"
            "Write a short news-style weather report: a headline on the first line, a summary paragraph, "
            "a few sentences covering temperature, humidity, rain, UV, wind and air quality, then advice. "
            "At most 220 words, plain text without markdown.")
    return llm.complete("weather_report_agent", SAFETY, user, template)
