"""Geographic utilities, Philadelphia neighborhood aliases, and landmark coordinates."""

import math
from typing import Dict, Optional, Tuple

EARTH_RADIUS_MILES = 3958.8

LANDMARKS: Dict[str, Tuple[float, float]] = {
    "city hall": (39.9526, -75.1652),
    "rittenhouse square": (39.9496, -75.1718),
    "fishtown": (39.9723, -75.1342),
    "university city": (39.9558, -75.1820),
    "old city": (39.9496, -75.1503),
    "south philly": (39.9329, -75.1611),
    "fairmount": (39.9678, -75.1732),
}

NEIGHBORHOOD_ALIASES: Dict[str, str] = {
    "fishtown": "Fishtown",
    "center city": "Center City",
    "midtown": "Center City / Chinatown / Midtown",
    "chinatown": "Center City / Chinatown / Midtown",
    "rittenhouse": "Rittenhouse Square / Logan Square",
    "old city": "Old City / Society Hill",
    "society hill": "Old City / Society Hill",
    "south philly": "South Philly",
    "passyunk": "South Philly / Passyunk / Queen Village",
    "queen village": "South Philly / Passyunk / Queen Village",
    "northern liberties": "Northern Liberties / Spring Garden",
    "university city": "University City / West Philly",
    "west philly": "University City / West Philly",
    "fairmount": "Fairmount / Art Museum",
    "manayunk": "Manayunk / Roxborough",
}


def haversine_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in miles between two (lat, lon) points."""
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(dlon / 2) ** 2
    )
    return 2.0 * EARTH_RADIUS_MILES * math.asin(math.sqrt(a))


def resolve_landmark(name: Optional[str]) -> Optional[Tuple[float, float]]:
    """Return (lat, lon) for a known Philadelphia landmark name, if present."""
    if not name:
        return None
    return LANDMARKS.get(name.strip().lower())
