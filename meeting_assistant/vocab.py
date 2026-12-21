"""Technical vocabulary: IT, networking and cybersecurity.

Two mechanisms:
* ``hotwords`` are fed to Whisper so it prefers these spellings.
* ``corrections`` fix common mis-hearings after transcription. Arabic speakers
  often say English terms with Arabic letters; those are mapped back to the
  Latin term so notes and translations keep the correct technical word.

Users can extend both lists in ``vocabulary.json`` in the app folder.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .config import app_home

DEFAULT_TERMS = [
    # networking
    "VLAN", "VPN", "SD-WAN", "MPLS", "BGP", "OSPF", "EIGRP", "DNS", "DHCP", "NAT", "TCP/IP", "UDP",
    "IPv4", "IPv6", "subnet", "gateway", "router", "switch", "access point", "Wi-Fi", "firewall",
    "load balancer", "proxy", "bandwidth", "latency", "packet loss", "QoS", "LAN", "WAN", "SFP",
    "fiber", "trunk", "spanning tree", "Cisco", "Fortinet", "FortiGate", "Palo Alto", "Juniper",
    "Aruba", "Meraki", "Huawei",
    # systems / cloud
    "Active Directory", "Azure", "Microsoft 365", "Intune", "Entra ID", "AWS", "VMware", "Hyper-V",
    "Kubernetes", "Docker", "Linux", "Windows Server", "backup", "disaster recovery", "RAID", "SAN",
    "NAS", "SLA", "ticket", "ServiceNow", "Jira", "API", "database", "SQL", "patch", "upgrade",
    "migration", "deployment", "server", "data center", "cloud",
    # security
    "SOC", "SIEM", "SOAR", "EDR", "XDR", "MFA", "2FA", "IAM", "PAM", "zero trust", "phishing",
    "ransomware", "malware", "vulnerability", "penetration test", "CVE", "patching", "encryption",
    "TLS", "SSL", "certificate", "IDS", "IPS", "WAF", "DLP", "NCA", "ECC", "ISO 27001", "NIST",
    "incident response", "threat intelligence", "CrowdStrike", "Splunk", "Sentinel", "Defender",
]

# Arabic-letter spellings of English terms -> the English term.
DEFAULT_CORRECTIONS = {
    "فايروول": "Firewall", "فاير وول": "Firewall", "فايرول": "Firewall",
    "سويتش": "Switch", "راوتر": "Router", "روتر": "Router",
    "سيرفر": "Server", "سيرفرات": "Servers",
    "في بي ان": "VPN", "في بي إن": "VPN", "ڤي بي إن": "VPN",
    "في لان": "VLAN", "ڤي لان": "VLAN",
    "باك اب": "backup", "باكب": "backup", "باك أب": "backup",
    "داتا سنتر": "data center", "داتا بيس": "database", "داتابيس": "database",
    "كلاود": "cloud", "أزور": "Azure", "ازور": "Azure",
    "أكتف دايركتوري": "Active Directory", "اكتف دايركتوري": "Active Directory",
    "سوك": "SOC", "سيم": "SIEM", "فيشنق": "phishing", "فيشينج": "phishing",
    "رانسوموير": "ransomware", "مالوير": "malware",
    "باتش": "patch", "ابديت": "update", "أبديت": "update", "ابقريد": "upgrade",
    "تكت": "ticket", "تيكت": "ticket", "اس ال اي": "SLA",
    "باندويدث": "bandwidth", "لاتنسي": "latency",
    "ملتي فاكتور": "multi-factor", "ام اف اي": "MFA",
}


def _user_file() -> Path:
    return app_home() / "vocabulary.json"


def load_vocabulary() -> tuple[list[str], dict[str, str]]:
    terms = list(DEFAULT_TERMS)
    corrections = dict(DEFAULT_CORRECTIONS)
    f = _user_file()
    if f.exists():
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            terms += [t for t in data.get("terms", []) if t not in terms]
            corrections.update(data.get("corrections", {}))
        except (OSError, ValueError):
            pass
    return terms, corrections


def save_user_vocabulary(terms: list[str], corrections: dict[str, str]) -> None:
    _user_file().write_text(
        json.dumps({"terms": terms, "corrections": corrections}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def user_vocabulary() -> dict:
    f = _user_file()
    if f.exists():
        try:
            return json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    return {"terms": [], "corrections": {}}


def hotwords_string(terms: list[str], limit: int = 60) -> str:
    """Whisper's prompt window is limited (~224 tokens); keep it short."""
    return ", ".join(terms[:limit])


# Arabic prefixes that may be glued to a borrowed word: و (and), ب/ف/ل/ك + ال (the)
_PREFIX = r"(و|ف)?(بال|لل|كال|ال)?"


def apply_corrections(text: str, corrections: dict[str, str]) -> str:
    """Replace whole words; also matches the word with و / ال / بال… glued on
    ("والفايروول" -> "و Firewall")."""
    if not corrections:
        return text
    for src in sorted(corrections, key=len, reverse=True):  # longest first: phrases win
        dst = corrections[src]
        arabic_key = bool(re.match(r"[\u0600-\u06FF]", src)) and not src.startswith("ال")
        prefix = _PREFIX if arabic_key else ""
        pattern = r"(?<![\w\u0600-\u06FF])" + prefix + re.escape(src) + r"(?![\w\u0600-\u06FF])"

        def repl(m, dst=dst, arabic_key=arabic_key):
            if not arabic_key:
                return dst
            conj = m.group(1) or ""
            article = m.group(2) or ""
            lead = {"بال": "بـ", "لل": "لـ", "كال": "كـ"}.get(article, "")
            return f"{conj}{lead}{' ' if conj or lead else ''}{dst}"

        text = re.sub(pattern, repl, text)
    return text
