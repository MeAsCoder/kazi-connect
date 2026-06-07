"""Generate a realistic seed dataset of Kenyan informal workers -> workers.csv.

In production this comes from your registration DB; for the dashboard demo it is a
self-contained CSV so the app deploys with zero database setup.
"""
import csv
import random

random.seed(42)

# Nairobi neighbourhood centroids (lat, lng)
HOODS = {
    "Kasarani": (-1.2196, 36.8966), "Roysambu": (-1.2167, 36.8833),
    "Umoja": (-1.2833, 36.8917), "Embakasi": (-1.3167, 36.9000),
    "Kibera": (-1.3133, 36.7892), "Westlands": (-1.2649, 36.8050),
    "Kilimani": (-1.2906, 36.7833), "Karen": (-1.3197, 36.7085),
    "Donholm": (-1.2920, 36.8870), "Ruaka": (-1.2050, 36.7800),
    "Kahawa": (-1.1830, 36.9230), "South B": (-1.3080, 36.8350),
    "Lavington": (-1.2790, 36.7700), "Ngara": (-1.2730, 36.8300),
    "CBD": (-1.2864, 36.8172),
}

TRADE_SKILLS = {
    "plumber": "Plumbing, leak repair, drainage, water tanks, pipe fitting",
    "electrician": "Electrical wiring, sockets, circuit breakers, solar, rewiring",
    "mason": "Masonry, bricklaying, plastering, foundations, concrete",
    "painter": "Painting, wall finishing, waterproofing, decoration",
    "welder": "Welding, metal gates, grills, steel fabrication",
    "carpenter": "Carpentry, furniture, cabinets, doors, wood finishing",
    "cleaner": "House cleaning, deep cleaning, laundry, fumigation",
    "driver": "Driving, delivery, logistics, airport transfers",
}

FIRST = ["Otieno", "Wanjiku", "Kamau", "Achieng", "Mwangi", "Njoroge", "Atieno",
         "Kiprono", "Mutua", "Chebet", "Omondi", "Wafula", "Njeri", "Barasa",
         "Kilonzo", "Wambui", "Onyango", "Cherono", "Maina", "Akinyi"]
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

rows = []
i = 0
for trade, skills in TRADE_SKILLS.items():
    for _ in range(5):  # 5 workers per trade -> 40 total
        i += 1
        hood = random.choice(list(HOODS))
        lat, lng = HOODS[hood]
        # small jitter so workers in the same estate don't overlap on the map
        lat += random.uniform(-0.012, 0.012)
        lng += random.uniform(-0.012, 0.012)
        rating_count = random.choice([0, 3, 8, 15, 22, 40, 60])
        avg_rating = 0.0 if rating_count == 0 else round(random.uniform(3.6, 4.9), 1)
        accepted = rating_count + random.randint(0, 8)
        completed = max(0, accepted - random.randint(0, 3))
        ndays = random.randint(4, 7)
        rows.append({
            "name": f"{random.choice(FIRST)} ({trade.title()})",
            "phone": f"+2547{random.randint(10,99)}{random.randint(100000,999999)}",
            "trade": trade,
            "skills": skills,
            "neighborhood": hood,
            "lat": round(lat, 5),
            "lng": round(lng, 5),
            "hourly_rate": random.choice([300, 350, 400, 500, 550, 600, 700, 800, 900]),
            "experience_years": random.randint(1, 15),
            "avg_rating": avg_rating,
            "rating_count": rating_count,
            "jobs_completed": completed,
            "jobs_accepted": accepted,
            "available_days": "|".join(sorted(random.sample(DAYS, ndays),
                                              key=lambda d: DAYS.index(d))),
        })

with open("workers.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

print(f"Wrote workers.csv with {len(rows)} workers across {len(TRADE_SKILLS)} trades")
